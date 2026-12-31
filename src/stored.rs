//! House numbers found the way the map writes them.
//!
//! Outside Europe a house number is often more than a number: "Edif 17", "Block 491", "R # 10", "Lot 333 0395", "SK49",
//! "E76", "8Б байр". No rule about the query can know them all, but the street does: once the search has found it, one of
//! its own house numbers may stand in the query word for word.

use crate::build::num_chars;
use crate::format::{Ent, Shard, NONE};

/// A query as its house numbers are compared: letters and digits only, and where its words begin and end.
pub(crate) struct Typed {
    chars: Vec<char>,
    /// (begin, end in `chars`, whether it holds a digit, whether it holds a letter, whether it stands before the first comma)
    words: Vec<(usize, usize, bool, bool, bool)>,
}

/// Scripts written without spaces: a house number may begin and end at any of their characters.
fn unspaced(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30FF | 0x3400..=0x9FFF | 0x0E00..=0x0E7F)
}

impl Typed {
    pub(crate) fn new(q: &str) -> Typed {
        let mut t = Typed { chars: Vec::with_capacity(q.len()), words: Vec::new() };
        let (mut open, mut front, mut before) = (false, true, ' ');
        for c in q.chars() {
            if !c.is_alphanumeric() {
                front &= c != ',';
                open = false;
                continue;
            }
            if !open || unspaced(c) != unspaced(before) {
                t.words.push((t.chars.len(), t.chars.len(), false, false, front));
                open = true;
            }
            before = c;
            let mut buf = [0; 4];
            t.chars.extend(num_chars(c.encode_utf8(&mut buf)));
            if let Some(w) = t.words.last_mut() {
                w.1 = t.chars.len();
                w.2 |= c.is_numeric();
                w.3 |= !c.is_numeric();
            }
        }
        t
    }

    /// Whether a house number that is more than digits may stand here: "SK49", or a number beside a short word.
    pub(crate) fn has_label(&self) -> bool {
        self.words.iter().enumerate().any(|(i, w)| {
            let short = |j: usize| self.words.get(j).is_some_and(|l| !l.2 && l.4 == w.4 && l.1 - l.0 <= 5);
            w.2 && w.4 && (w.3 || (i > 0 && short(i - 1)) || short(i + 1))
        })
    }

    fn at(&self, what: &[char]) -> impl Iterator<Item = (usize, usize)> + '_ {
        let n = what.len();
        let what = what.to_vec();
        let edge = |p: usize| self.words.iter().any(|w| w.0 == p || w.1 == p) || self.chars.get(p).is_some_and(|c| unspaced(*c));
        (0..(self.chars.len() + 1).saturating_sub(n.max(1)))
            .filter(move |&p| n > 0 && self.chars[p..p + n] == what[..] && edge(p) && edge(p + n))
            .map(move |p| (p, p + n))
    }

    /// The longest of the street's house numbers that stands in the query, unless the query has another number that
    /// neither the street's name nor its postcode explains ("Main Street 12 Apt 3B" is not the house "3B").
    pub(crate) fn house(&self, s: &Shard, e: &Ent) -> Option<(u32, i32, i32, usize)> {
        if e.kind != 1 || e.nnum == 0 || !self.words.iter().any(|w| w.2) {
            return None;
        }
        let mut buf = String::new();
        let name: Vec<char> = num_chars(s.strs().get(e.name, &mut buf)).collect();
        let postcode: Vec<char> = if e.postcode == NONE { vec![] } else { num_chars(s.strs().get(e.postcode, &mut buf)).collect() };
        let named: Vec<(usize, usize)> = self.at(&name).collect();
        let holds = |all: &[char], part: &[char]| !part.is_empty() && all.windows(part.len()).any(|w| w == part);
        let mut best: Option<(u32, i32, i32, usize)> = None;
        s.nums(e, |i, h| {
            let text = h.text();
            // (most house numbers are plain, and those the search has compared already)
            if text.bytes().all(|b| b.is_ascii_digit()) || !text.chars().any(char::is_numeric) {
                return true;
            }
            let num: Vec<char> = num_chars(&text).collect();
            if num.len() < 2 || num.len() > self.chars.len() || best.is_some_and(|b| b.3 >= num.len()) || num == postcode {
                return true;
            }
            if named.is_empty() && holds(&name, &num) {
                return true;
            }
            let fits = |&(a, b): &(usize, usize)| {
                named.iter().all(|n| b <= n.0 || a >= n.1)
                    && self.words.iter().all(|w| {
                        let word = &self.chars[w.0..w.1];
                        !w.2 || !w.4 || (w.0 < b && w.1 > a) || holds(&name, word) || holds(&postcode, word)
                    })
            };
            if self.at(&num).any(|m| fits(&m)) {
                best = Some((i, h.x, h.y, num.len()));
            }
            true
        });
        best
    }
}
