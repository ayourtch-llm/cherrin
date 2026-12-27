//! Which parts of a long conversation the full layers still keep.
//!
//! A piece is [`PIECE`] consecutive positions, which is how much of their cache those layers read at once. Each kept
//! piece has a slot in the cache. With a limit, starting a new piece drops an old one: its keys and values stay where
//! they are until the slot is needed again, which is as late as possible, so that tokens before the drop, undone
//! guesses and a conversation that goes back a little still find them.
//!
//! Whole pieces, because the model copes with text that's missing, but not with text that it half sees
//! (`docs/NOTES.md`, "Forgetting the oldest part"). What is dropped only depends on positions, never on how tokens
//! were split into batches.
use std::collections::{BTreeMap, VecDeque};

use anyhow::{Result, ensure};

/// Positions in a piece.
pub const PIECE: usize = 128;
/// The latest pieces are never dropped: sliding layers still see their tokens.
const RECENT: usize = 16;
/// "Never", as a position.
pub const KEPT: u32 = u32::MAX;

/// A piece's place in the cache, and the position from which it counts as dropped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub slot: u32,
    pub dropped_at: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Pieces {
    slots: usize,
    /// Most pieces to keep in view, if any are to be forgotten.
    limit: Option<usize>,
    /// The first pieces, which are never dropped.
    pinned: usize,
    /// By number: the pieces whose keys and values are still in the cache, dropped or not.
    places: BTreeMap<usize, Place>,
    /// Slots that may be written, the one to take next first. Those of dropped pieces come last.
    free: VecDeque<u32>,
    /// Dropped pieces whose slots were written since, and where they were dropped. Up to there, they can't be missed.
    gone: Vec<(usize, u32)>,
}

/// Most tokens that can be pinned with a limit, so that the latest pieces fit too.
pub fn most_pinned(limit: usize) -> usize {
    (limit / PIECE).saturating_sub(RECENT) * PIECE
}

impl Pieces {
    /// For a cache of `tokens` positions. `limit` is how many tokens to keep in view at most, if any are to be
    /// forgotten. It must leave some slots free, for going back.
    pub fn new(tokens: usize, limit: Option<usize>) -> Result<Self> {
        let slots = tokens.div_ceil(PIECE);
        let limit = limit.map(|tokens| tokens / PIECE);
        if let Some(limit) = limit {
            ensure!(
                limit > RECENT && limit < slots,
                "to forget, the limit must be over {} tokens and below the context of {tokens}",
                RECENT * PIECE
            );
        }
        Ok(Self {
            slots,
            limit,
            pinned: usize::from(limit.is_some()),
            places: BTreeMap::new(),
            free: (0..slots as u32).collect(),
            gone: Vec::new(),
        })
    }

    /// The same table for another text.
    pub fn emptied(&self) -> Self {
        Self {
            places: BTreeMap::new(),
            free: (0..self.slots as u32).collect(),
            gone: Vec::new(),
            ..self.clone()
        }
    }

    pub fn forgets(&self) -> bool {
        self.limit.is_some()
    }

    /// Whether a text up to `position` is all there, each piece in the slot of its number. Then it can be saved as of
    /// there.
    pub fn is_whole(&self, position: usize) -> bool {
        (0..position.div_ceil(PIECE)).all(|piece| {
            let place = self.places.get(&piece);
            place.is_some_and(|p| p.slot as usize == piece && p.dropped_at as usize >= position)
        })
    }

    /// Never drop the first `tokens` positions, of a text that was read up to `position`. Under a limit, Piece 0 is
    /// always kept even when `tokens == 0`. Returns false, and changes nothing, if other pieces may have been dropped
    /// than if this had been said at the start.
    pub fn pin(&mut self, tokens: usize, position: usize) -> bool {
        let pinned = if self.limit.is_some() {
            tokens.div_ceil(PIECE).max(1)
        } else {
            tokens.div_ceil(PIECE)
        };
        let same = pinned == self.pinned || self.limit.is_none() || self.is_whole(position);
        if same {
            self.pinned = pinned;
        }
        same
    }

    fn in_view(&self) -> usize {
        self.places.values().filter(|place| place.dropped_at == KEPT).count()
    }

    /// Make room for the piece that starts at `position`, which must be the next one. With a limit, that may drop
    /// another piece from this position on.
    pub fn start(&mut self, position: usize) -> Result<()> {
        ensure!(
            position.is_multiple_of(PIECE),
            "a piece starts at a multiple of {PIECE}"
        );
        let piece = position / PIECE;
        ensure!(
            self.places.keys().next_back().is_none_or(|&last| last + 1 == piece),
            "pieces start one after another"
        );
        if let Some(limit) = self.limit {
            while self.in_view() >= limit {
                // The oldest that may go.
                let candidates = self.places.iter().filter(|(_, place)| place.dropped_at == KEPT);
                let victim = { candidates }
                    .map(|(&n, _)| n)
                    .find(|&n| n >= self.pinned && n + RECENT < piece);
                let Some(victim) = victim else { break };
                let place = self.places.get_mut(&victim).expect("it was just found");
                place.dropped_at = position as u32;
                self.free.push_back(place.slot);
            }
        }
        // Its own if that holds nothing, so that a text which went back can be saved like any other.
        let own = self.free.iter().position(|&slot| slot as usize == piece);
        let own = own.filter(|_| self.places.values().all(|place| place.slot as usize != piece));
        let slot = self.free.remove(own.unwrap_or(0));
        let slot = slot.ok_or_else(|| anyhow::anyhow!("the context of {} tokens is full", self.slots * PIECE))?;
        let overwritten = self.places.extract_if(.., |_, place| place.slot == slot);
        self.gone.extend(overwritten.map(|(n, place)| (n, place.dropped_at)));
        self.places.insert(piece, Place { slot, dropped_at: KEPT });
        Ok(())
    }

    /// Whether the text up to `position` could be continued differently: nothing that was in view there may have been
    /// overwritten.
    pub fn can_go_back_to(&self, position: usize) -> bool {
        let missed = |&(piece, dropped_at): &(usize, u32)| piece * PIECE < position && dropped_at as usize >= position;
        !self.gone.iter().any(missed)
    }

    /// Forget everything from `position` on, as if it had never been read: pieces that started there or later, and
    /// drops that happened there or later. Fails if [`can_go_back_to`](Self::can_go_back_to) says so.
    pub fn back_to(&mut self, position: usize) -> Result<()> {
        ensure!(
            self.can_go_back_to(position),
            "too far back: what was dropped since has been overwritten"
        );
        self.gone.retain(|&(piece, _)| piece * PIECE < position);
        let started = self.places.split_off(&position.div_ceil(PIECE));
        for place in started.into_values().rev() {
            // Those of dropped pieces are free already, but hold nothing of use any more.
            self.free.retain(|&slot| slot != place.slot);
            self.free.push_front(place.slot);
        }
        for place in self
            .places
            .values_mut()
            .filter(|p| p.dropped_at != KEPT && p.dropped_at as usize >= position)
        {
            place.dropped_at = KEPT;
            self.free.retain(|&slot| slot != place.slot);
        }
        Ok(())
    }

    /// Where a position's keys and values are, as an entry of the cache. Its piece must have been started.
    pub fn entry(&self, position: usize) -> usize {
        self.places[&(position / PIECE)].slot as usize * PIECE + position % PIECE
    }

    /// The pieces that a token at `first` or later can see, by split: start position, first entry and the position
    /// from which it's dropped, in rising order. A piece goes to the split that is its number modulo `splits`.
    pub fn lists(&self, first: usize, splits: usize) -> Vec<Vec<[u32; 3]>> {
        let mut lists = vec![Vec::new(); splits];
        for (&piece, place) in &self.places {
            if place.dropped_at as usize > first {
                lists[piece % splits].push([(piece * PIECE) as u32, place.slot * PIECE as u32, place.dropped_at]);
            }
        }
        lists
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(pieces: &mut Pieces, range: std::ops::Range<usize>) {
        for position in range.filter(|p| p.is_multiple_of(PIECE)) {
            pieces.start(position).unwrap();
        }
    }

    /// The numbers of the pieces that a token at `position` sees.
    fn seen(pieces: &Pieces, position: usize) -> Vec<u32> {
        let mut all: Vec<u32> = pieces
            .lists(position, 4)
            .concat()
            .iter()
            .map(|p| p[0] / PIECE as u32)
            .collect();
        all.sort();
        all
    }

    #[test]
    fn without_a_limit_nothing_moves() {
        let mut pieces = Pieces::new(1000, None).unwrap();
        read(&mut pieces, 0..1000);
        assert!(pieces.is_whole(1000) && !pieces.forgets());
        assert_eq!(pieces.entry(999), 999);
        assert_eq!(seen(&pieces, 999), (0..8).collect::<Vec<_>>());
        // A piece goes to the split of its number, in rising order.
        assert_eq!(pieces.lists(0, 4)[1], [[128, 128, KEPT], [640, 640, KEPT]]);
        assert!(pieces.start(1024).is_err(), "the context is full");
    }

    #[test]
    fn the_oldest_goes_first_but_not_what_is_pinned_or_recent() {
        let limit = (RECENT + 4) * PIECE;
        let mut pieces = Pieces::new(limit + 8 * PIECE, Some(limit)).unwrap();
        assert!(pieces.pin(200, 0));
        read(&mut pieces, 0..limit);
        assert!(pieces.is_whole(limit));
        // The first two pieces hold the pinned positions. The third goes when the limit is reached.
        pieces.start(limit).unwrap();
        assert!(pieces.is_whole(limit) && !pieces.is_whole(limit + 1));
        assert!(
            pieces.pin(129, limit + 1) && !pieces.pin(0, limit + 1),
            "another piece would have gone"
        );
        let now: Vec<u32> = [0, 1].into_iter().chain(3..=(RECENT + 4) as u32).collect();
        assert_eq!(seen(&pieces, limit), now);
        // A token just before still sees it, and its keys and values are where they were.
        assert!(seen(&pieces, limit - 1).contains(&2));
        assert_eq!(pieces.entry(2 * PIECE + 5), 2 * PIECE + 5);
        // Long after, the same number is in view, and slots are used again.
        read(&mut pieces, limit + PIECE..limit * 3);
        assert_eq!(seen(&pieces, limit * 3 - 1).len(), RECENT + 4);
        assert!(seen(&pieces, limit * 3 - 1).starts_with(&[0, 1]));
        assert!(pieces.entry(limit * 3 - 1) < limit + 8 * PIECE);
    }

    #[test]
    fn going_back_undoes_drops_while_their_slots_are_untouched() {
        let limit = (RECENT + 4) * PIECE;
        let mut pieces = Pieces::new(limit + 3 * PIECE, Some(limit)).unwrap();
        read(&mut pieces, 0..limit);
        let before = pieces.clone();
        // One piece on: its drop can be undone, to the middle of a piece too.
        pieces.start(limit).unwrap();
        let mut undone = pieces.clone();
        undone.back_to(limit).unwrap();
        assert_eq!(undone, before);
        pieces.back_to(limit + 7).unwrap();
        assert!(
            seen(&pieces, limit + 7).len() == RECENT + 4
                && seen(&pieces, limit + 7).contains(&0)
                && !seen(&pieces, limit + 7).contains(&1)
        );
        // Three free slots last for three more pieces. Then the first dropped piece is overwritten.
        read(&mut pieces, limit + PIECE..limit + 3 * PIECE);
        assert!(pieces.can_go_back_to(limit));
        pieces.start(limit + 3 * PIECE).unwrap();
        assert!(pieces.clone().back_to(limit).is_err());
        // Not that far back is fine.
        pieces.back_to(limit + 2 * PIECE).unwrap();
    }

    /// As for a new conversation with the same system prompt.
    #[test]
    fn the_pinned_start_can_always_be_gone_back_to() {
        let limit = (RECENT + 4) * PIECE;
        let mut pieces = Pieces::new(limit + 3 * PIECE, Some(limit)).unwrap();
        pieces.pin(200, 0);
        read(&mut pieces, 0..limit * 4);
        assert!(!pieces.can_go_back_to(PIECE * 3));
        pieces.back_to(200).unwrap();
        // It can be saved again, until something is dropped.
        read(&mut pieces, 200..limit + 1);
        assert!(pieces.is_whole(limit) && !pieces.is_whole(limit + 1));
    }

    /// Wherever it went back to, a table shows what one does that never did, and each piece still has its own data.
    #[test]
    fn going_back_leaves_no_trace() {
        let mut random = 1u64;
        let mut below = |n: usize| {
            random = random
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (random >> 33) as usize % n
        };
        for spare in [1, 3, 9] {
            let limit = (RECENT + 4) * PIECE;
            let slots = RECENT + 4 + spare;
            let new = || {
                let mut pieces = Pieces::new(slots * PIECE, Some(limit)).unwrap();
                pieces.pin(200, 0);
                pieces
            };
            // Which piece was last written to each slot, and when.
            let (mut pieces, mut data, mut written) = (new(), vec![(usize::MAX, 0); slots], vec![0; 1000]);
            let (mut at, mut refused, mut went) = (0, 0, 0);
            for round in 1..2000 {
                let to = at + below(6 * PIECE);
                for position in (at..to).filter(|p| p.is_multiple_of(PIECE)) {
                    pieces.start(position).unwrap();
                    let piece = position / PIECE;
                    written[piece] = round;
                    data[pieces.entry(position) / PIECE] = (piece, round);
                }
                at = to;
                let back = if at > 100 * PIECE {
                    200
                } else {
                    at - below(at.min(12 * PIECE) + 1)
                };
                if below(2) == 0 || back == 200 {
                    if pieces.can_go_back_to(back) {
                        pieces.back_to(back).unwrap();
                        (at, went) = (back, went + 1);
                    } else {
                        refused += 1;
                    }
                }
                let mut fresh = new();
                read(&mut fresh, 0..at);
                assert_eq!(seen(&pieces, at), seen(&fresh, at));
                for [start, entry, _] in pieces.lists(at, 4).concat() {
                    let piece = start as usize / PIECE;
                    assert_eq!(data[entry as usize / PIECE], (piece, written[piece]), "overwritten");
                }
            }
            assert!(refused > 20 && went > 20, "{refused} refused, {went} went");
        }
    }

    #[test]
    fn limits_must_leave_room() {
        assert!(Pieces::new(8192, Some(8192)).is_err());
        assert!(Pieces::new(8192, Some(RECENT * PIECE)).is_err());
        assert!(Pieces::new(8192, Some(4096)).is_ok());
    }

    #[test]
    fn piece_zero_stays_pinned_under_forget() {
        for limit in [4096usize, 8192] {
            for (shared, first_dropped) in [(0, 1u32), (1, 1), (127, 1), (128, 1), (129, 2)] {
                let mut pieces = Pieces::new(limit + 4 * PIECE, Some(limit)).unwrap();
                assert!(pieces.pin(shared, 0));
                read(&mut pieces, 0..limit);
                assert!(pieces.is_whole(limit));
                pieces.start(limit).unwrap();
                let visible = seen(&pieces, limit);
                assert!(
                    visible.contains(&0),
                    "piece 0 must stay pinned (limit={limit}, shared={shared})"
                );
                assert!(
                    !visible.contains(&first_dropped),
                    "expected piece {first_dropped} dropped first (limit={limit}, shared={shared})"
                );
                // Incompatible pin after turnover must be rejected without mutating state.
                let other = if first_dropped == 1 { 129 } else { 0 };
                let before = pieces.clone();
                assert!(!pieces.pin(other, limit + 1));
                assert_eq!(pieces, before);
                assert!(pieces.pin(shared, limit + 1));
            }
        }
        // Full retention is unchanged.
        let mut full = Pieces::new(1024, None).unwrap();
        assert!(full.pin(0, 0));
        read(&mut full, 0..1024);
        assert_eq!(seen(&full, 1023), (0..8).collect::<Vec<_>>());
    }
}
