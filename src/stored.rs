//! House numbers found the way the map writes them.
//!
//! Outside Europe a house number is often more than a number: "Edif 17", "Block 491", "R # 10", "Lot 333 0395", "SK49",
//! "E76", "8Б байр". No rule about the query can know them all, but the street does: once the search has found it, one of
//! its own house numbers may stand in the query word for word.

use crate::build::num_chars;
use crate::format::{Ent, Num, Shard, NONE};

/// Upper bound on normalized query characters inspected by `Typed` so long adversarial inputs stay bounded.
const MAX_TYPED_CHARS: usize = 200;
/// Upper bound on house numbers scanned per street so mega-streets cannot amplify CPU cost.
const MAX_STORED_SCAN: u32 = 4000;

#[derive(Clone, Copy)]
struct Word {
    start: usize,
    end: usize,
    has_digit: bool,
    has_letter: bool,
    seg: u16,
}

/// A query as its house numbers are compared: letters and digits only, word boundaries, and comma segments.
pub(crate) struct Typed {
    chars: Vec<char>,
    words: Vec<Word>,
    /// O(1) word/unspaced-character boundary bitmap of length `chars.len() + 1`.
    edges: Vec<bool>,
}

/// Scripts written without spaces: a house number may begin and end at any of their characters.
#[inline]
fn unspaced(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30FF | 0x3400..=0x9FFF | 0x0E00..=0x0E7F)
}

/// Splits `s` into normalized non-empty whole tokens plus their concatenation (matching `Typed::new`).
fn tokenize_norm(s: &str) -> (Vec<char>, Vec<Vec<char>>) {
    let mut joined = Vec::with_capacity(s.len());
    let mut words: Vec<Vec<char>> = Vec::new();
    let mut open = false;
    let mut before = ' ';
    let mut utf8_buf = [0u8; 4];
    for c in s.chars() {
        if !c.is_alphanumeric() {
            open = false;
            continue;
        }
        let mut nb = ['\0'; 4];
        let mut nlen = 0usize;
        for nc in num_chars(c.encode_utf8(&mut utf8_buf)) {
            if nlen < nb.len() {
                nb[nlen] = nc;
                nlen += 1;
            }
        }
        if nlen == 0 {
            open = false;
            continue;
        }
        if !open || unspaced(c) != unspaced(before) {
            words.push(Vec::new());
            open = true;
        }
        before = c;
        joined.extend_from_slice(&nb[..nlen]);
        if let Some(w) = words.last_mut() {
            w.extend_from_slice(&nb[..nlen]);
        }
    }
    (joined, words)
}

/// Writes the normalized characters of `h` into `out` without heap allocation.
#[inline]
fn push_norm_num(h: &Num<'_>, out: &mut Vec<char>) {
    out.clear();
    if h.n != u32::MAX {
        let mut digits = [0u8; 10];
        let mut len = 0usize;
        let mut v = h.n;
        loop {
            digits[len] = b'0' + (v % 10) as u8;
            len += 1;
            v /= 10;
            if v == 0 {
                break;
            }
        }
        for &d in digits[..len].iter().rev() {
            out.push(d as char);
        }
    }
    out.extend(num_chars(h.rest));
}

impl Typed {
    pub(crate) fn new(q: &str) -> Typed {
        let mut chars = Vec::with_capacity(q.len().min(MAX_TYPED_CHARS));
        let mut words: Vec<Word> = Vec::new();
        let (mut open, mut seg, mut before) = (false, 0u16, ' ');
        let mut utf8_buf = [0u8; 4];
        for c in q.chars() {
            if !c.is_alphanumeric() {
                if c == ',' {
                    seg = seg.saturating_add(1);
                }
                open = false;
                continue;
            }
            let mut nb = ['\0'; 4];
            let mut nlen = 0usize;
            for nc in num_chars(c.encode_utf8(&mut utf8_buf)) {
                if nlen < nb.len() {
                    nb[nlen] = nc;
                    nlen += 1;
                }
            }
            // Characters dropped by `num_chars` (such as '之', '號', '号') act as separators so they never
            // create phantom zero-length words that spuriously trigger `has_label()`.
            if nlen == 0 {
                open = false;
                continue;
            }
            if chars.len() + nlen > MAX_TYPED_CHARS {
                break;
            }
            if !open || unspaced(c) != unspaced(before) {
                words.push(Word { start: chars.len(), end: chars.len(), has_digit: false, has_letter: false, seg });
                open = true;
            }
            before = c;
            chars.extend_from_slice(&nb[..nlen]);
            if let Some(w) = words.last_mut() {
                w.end = chars.len();
                w.has_digit |= c.is_numeric();
                w.has_letter |= !c.is_numeric();
            }
        }
        let mut edges = vec![false; chars.len() + 1];
        for w in &words {
            edges[w.start] = true;
            edges[w.end] = true;
        }
        for (i, &ch) in chars.iter().enumerate() {
            if unspaced(ch) {
                edges[i] = true;
                edges[i + 1] = true;
            }
        }
        Typed { chars, words, edges }
    }

    /// Whether a house number that is more than digits may stand here: "SK49", or a number beside a short word.
    pub(crate) fn has_label(&self) -> bool {
        self.words.iter().enumerate().any(|(i, w)| {
            let short =
                |j: usize| self.words.get(j).is_some_and(|l| !l.has_digit && l.seg == w.seg && l.end > l.start && l.end - l.start <= 5);
            w.has_digit && w.seg == 0 && (w.has_letter || (i > 0 && short(i - 1)) || short(i + 1))
        })
    }

    fn at<'a>(&'a self, what: &'a [char]) -> impl Iterator<Item = (usize, usize)> + 'a {
        let n = what.len();
        let end = if n == 0 || n > self.chars.len() { 0 } else { self.chars.len() - n + 1 };
        (0..end).filter(move |&p| self.edges[p] && self.edges[p + n] && self.chars[p..p + n] == *what).map(move |p| (p, p + n))
    }

    /// The longest of the street's house numbers that stands in the query (within `bbox` when set), unless the
    /// query has another unexplained number in the same comma segment or segment 0 ("Main Street 12 Apt 3B" or
    /// "Suva, Main Street 12 Apt 3B" is not the house "3B"), and never matching a postcode token/span.
    pub(crate) fn house(&self, s: &Shard, e: &Ent<'_>, bbox: Option<[f64; 4]>, query_pcs: &[Vec<char>]) -> Option<(u32, i32, i32, usize)> {
        if e.kind != 1 || e.nnum == 0 || !self.words.iter().any(|w| w.has_digit) {
            return None;
        }
        let mut buf = String::new();
        let (name_joined, name_words) = tokenize_norm(s.strs().get(e.name, &mut buf));
        let (pc_joined, pc_words) =
            if e.postcode == NONE { (Vec::new(), Vec::new()) } else { tokenize_norm(s.strs().get(e.postcode, &mut buf)) };
        let named: Vec<(usize, usize)> = self.at(&name_joined).collect();
        let mut pc_spans: Vec<(usize, usize)> = Vec::new();
        if !pc_joined.is_empty() {
            pc_spans.extend(self.at(&pc_joined));
        }
        for qpc in query_pcs {
            if !qpc.is_empty() {
                pc_spans.extend(self.at(qpc));
            }
        }
        // Precompute digit-bearing query words not explained by whole tokens of the street name or postcode.
        let mut unexplained: Vec<(usize, usize, u16)> = Vec::new();
        for w in &self.words {
            if !w.has_digit {
                continue;
            }
            let wslice = &self.chars[w.start..w.end];
            let explained = name_words.iter().any(|nw| nw.as_slice() == wslice)
                || wslice == pc_joined.as_slice()
                || pc_words.iter().any(|pw| pw.as_slice() == wslice)
                || pc_spans.iter().any(|&(pa, pb)| w.start >= pa && w.end <= pb);
            if !explained {
                unexplained.push((w.start, w.end, w.seg));
            }
        }

        let mut num_buf: Vec<char> = Vec::with_capacity(24);
        let mut best: Option<(u32, i32, i32, usize)> = None;
        let mut scanned = 0u32;
        let unit = s.unit();
        s.nums(e, |i, h| {
            scanned += 1;
            if scanned > MAX_STORED_SCAN {
                return false;
            }
            // Plain numeric house numbers are already handled by `run()`; skip without allocating.
            if h.n != u32::MAX && h.rest.is_empty() {
                return true;
            }
            if h.n == u32::MAX && !h.rest.chars().any(char::is_numeric) {
                return true;
            }
            if bbox.is_some_and(|b| !crate::world::bbox_contains(b, h.x as f64 / unit, h.y as f64 / unit)) {
                return true;
            }
            push_norm_num(&h, &mut num_buf);
            if num_buf.len() < 2
                || num_buf.len() > self.chars.len()
                || best.is_some_and(|b| b.3 >= num_buf.len())
                || num_buf == pc_joined
                || pc_words.contains(&num_buf)
                || query_pcs.contains(&num_buf)
            {
                return true;
            }
            if named.is_empty() && (num_buf == name_joined || name_words.contains(&num_buf)) {
                return true;
            }
            let pure_digits = num_buf.iter().all(char::is_ascii_digit);
            let fits = |&(a, b): &(usize, usize)| {
                // Punctuated numeric houses ("1/2", "113-55") fold to pure digits; require them to span multiple
                // query tokens so they never collide with unbroken plain numbers ("12") or ZIP codes ("11355").
                if pure_digits && self.words.iter().any(|w| w.start == a && w.end == b) {
                    return false;
                }
                if !named.iter().all(|&(na, nb)| b <= na || a >= nb) {
                    return false;
                }
                if !pc_spans.iter().all(|&(pa, pb)| b <= pa || a >= pb) {
                    return false;
                }
                let hit_seg = self.words.iter().find(|w| w.start < b && w.end > a).map_or(0, |w| w.seg);
                // Never glue a house number across a comma boundary ("Main Street 12, A, Suva" != "12A").
                if !self.words.iter().filter(|w| w.start < b && w.end > a).all(|w| w.seg == hit_seg) {
                    return false;
                }
                unexplained.iter().all(|&(ws, we, wseg)| wseg > hit_seg || (ws < b && we > a))
            };
            if self.at(&num_buf).any(|m| fits(&m)) {
                best = Some((i, h.x, h.y, num_buf.len()));
            }
            true
        });
        best
    }
}
