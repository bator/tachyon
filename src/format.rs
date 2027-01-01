//! The shard file: one read-only file per country, memory-mapped, never loaded.
//!
//! A shard is a header, a table of sections and the sections themselves, each starting on an 8-byte boundary so
//! the arrays of numbers in it can be read in place. Nothing is parsed when a shard opens: the operating system
//! pages in what a search touches and drops it again under memory pressure. docs/format.md describes every
//! section.
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub const MAGIC: &[u8; 8] = b"TACHYON\x04";
/// The format before: every entry one varint record (`EntData`). Still read.
pub const MAGIC_V3: &[u8; 8] = b"TACHYON\x03";
/// Legacy v3 shard magic accepted on read.
pub const MAGIC_LEGACY: &[u8; 8] = b"ORTOLAN\x03";
pub const NONE: u32 = u32::MAX;
/// Strings and words are front-coded in blocks of this many.
pub const FC_BLOCK: usize = 16;
/// Entry records are addressed in blocks of this many.
pub const ENT_BLOCK: usize = 8;
/// Hot rows and cold records (v4) are addressed in blocks of this many.
pub const HOT_BLOCK: usize = 16;
/// Street lines (v4) are addressed in blocks of this many streets.
pub const GEOM_BLOCK: usize = 16;
/// The layout of a v4 shard this build writes and reads (`Meta::rev`). 1: house OSM ids are found through the
/// cold record (no `NumOsmOff`), house number offsets count from a base at the head of the cold block, and
/// `GeomOff` has one entry a block of `GEOM_BLOCK` streets. 2: as 1, with every field of a hot row and every
/// word number bit-packed at the bits this shard's largest value needs (`Hot` holds bits, not bytes), and the
/// word masks folded onto 32 bits (`Masks::Folded`).
pub const V4_REV: u8 = 2;
/// The oldest layout of a v4 shard still read.
pub const V4_REV_MIN: u8 = 1;
/// No offset: an entry without house OSM ids (`Ent::num_osm_off`).
pub const NONE_OFF: u64 = u64::MAX;
/// Default coordinate scale on legacy shards (`Meta::coord_scale == 0`): 1e-5 degrees (~1.1 m).
pub const UNIT: f64 = 1e5;
/// High-precision coordinate scale written by new shards (`Meta::coord_scale == COORD_SCALE_E7`): 1e-7 degrees (~1.1 cm).
pub const COORD_SCALE_E7: u32 = 10_000_000;
/// Legacy grid cell width in 1e-5 degree units: 0.01 degrees (~1.1 km).
pub const CELL: i32 = 1000;

/// Wraps a longitudinal `0.01°` grid column index `cx` across the `±180°` antimeridian (`[-18000, 18000)`).
#[inline]
pub fn wrap_grid_x(cx: i32) -> i32 {
    const MIN_X: i64 = -18_000;
    const PERIOD: i64 = 36_000;
    ((cx as i64 - MIN_X).rem_euclid(PERIOD) + MIN_X) as i32
}
/// How many of its most important entries a very common beginning of a word keeps ready.
pub const PFX_TOP: usize = 64;
pub const PFX_KEY: usize = 16;
/// A beginning shared by more words than this keeps its most important entries ready.
pub const PFX_MIN_WORDS: usize = 1500;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum Sec {
    Meta = 1,
    StrBlocks,
    StrData,
    DictBlocks,
    DictData,
    DictMask,
    DictLen,
    PostOff,
    PostData,
    EntBlocks,
    EntData,
    AdmOff,
    AdmData,
    ClsOff,
    ClsData,
    NumData,
    GridKeys,
    GridOff,
    GridData,
    Phon,
    PfxKeys,
    PfxIds,
    Cover,
    DictPairs,
    AdmWords,
    AdmMemOff,
    AdmMem,
    GeomOff,
    GeomData,
    LangNames,
    WordBloom,
    AdmLangNames,
    NumOsmOff,
    NumOsmData,
    EntHot,
    EntHotOff,
    EntCold,
    EntColdOff,
}
const N_SEC: usize = 39;

/// How wide a hot row's (v4) fields are where that depends on the shard; all 0 in a v3 shard. Layout revision 1:
/// `class`, `adm`, `x`, `y` and `word` in bytes, the rest unused. Revision 2: every field in bits.
#[derive(Serialize, Deserialize, Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hot {
    pub class: u8,
    pub adm: u8,
    pub x: u8,
    pub y: u8,
    pub word: u8,
    /// the word counts `nw`, `nn`, `nx`, `nc` (revision 2)
    #[serde(default, skip_serializing_if = "is_zero4")]
    pub counts: [u8; 4],
    /// where the entry's words begin behind its block's rows, and its cold record in the block's, in bytes
    /// (revision 2; a `u16` each in revision 1)
    #[serde(default, skip_serializing_if = "is_zero")]
    pub word_at: u8,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cold_at: u8,
}
fn is_zero(v: &u8) -> bool {
    *v == 0
}
fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}
fn is_zero4(v: &[u8; 4]) -> bool {
    *v == [0; 4]
}
impl Hot {
    /// The fixed part of a row: flags, importance, rank, the four word counts (revision 1).
    pub const FIXED: usize = 7;
    /// After the fields: where the entry's words begin behind its block's rows, and its cold record in the
    /// block's (a `u16` each, in bytes; revision 1).
    pub const TAIL: usize = 4;
    /// A row's length in bytes (revision 1).
    pub fn row(&self) -> usize {
        Hot::FIXED + self.class as usize + self.adm as usize + self.x as usize + self.y as usize + Hot::TAIL
    }
    /// The fewest bytes that hold `max`.
    pub fn width(max: u64) -> u8 {
        assert!(max <= u32::MAX as u64, "a hot field over 32 bits");
        (1 + (max >= 1 << 8) as u8) + (max >= 1 << 16) as u8 + (max >= 1 << 24) as u8
    }
    /// The fewest bits that hold `max` (0 for 0).
    pub fn bits(max: u64) -> u8 {
        assert!(max <= u32::MAX as u64, "a hot field over 32 bits");
        (64 - max.leading_zeros()) as u8
    }
}

/// The fields of a hot row, in the order they are stored.
pub mod hf {
    pub const FLAGS: usize = 0;
    pub const IMP: usize = 1;
    pub const RANK: usize = 2;
    pub const NW: usize = 3;
    pub const NN: usize = 4;
    pub const NX: usize = 5;
    pub const NC: usize = 6;
    pub const CLASS: usize = 7;
    pub const ADM: usize = 8;
    pub const X: usize = 9;
    pub const Y: usize = 10;
    pub const WORD_AT: usize = 11;
    pub const COLD_AT: usize = 12;
    pub const N: usize = 13;
}

/// A v4 shard's hot rows as bit positions, for either layout revision: a revision-1 row is the case of every
/// field a whole number of bytes. Little-endian bit order: field `k` of row `i` of a block starting at byte `b`
/// is the `width[k]` bits from bit `8 * b + i * row + at[k]`.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Layout {
    pub width: [u8; hf::N],
    pub at: [u16; hf::N],
    mask: [u32; hf::N],
    /// a row's length in bits
    pub row: usize,
    /// the bits of a word number
    pub word: u32,
    word_mask: u32,
}
impl Layout {
    pub fn new(width: [u8; hf::N], word: u8) -> Layout {
        let mut l = Layout { width, word: word as u32, word_mask: mask(word), ..Default::default() };
        // (a row is at most 3 * 8 + 4 * 8 + 6 * 32 bits)
        let mut at = 0;
        for (k, &w) in width.iter().enumerate() {
            l.at[k] = at;
            l.mask[k] = mask(w);
            at += w as u16;
        }
        l.row = at as usize;
        l
    }
    /// The layout `meta.hot` describes in layout revision `rev`.
    pub fn of(h: &Hot, rev: u8) -> Result<Layout, String> {
        match rev {
            1 => {
                if [h.class, h.adm, h.x, h.y, h.word].iter().any(|w| !(1..=4).contains(w)) {
                    return Err(format!("hot row field widths out of range ({h:?})"));
                }
                let b = |w: u8| 8 * w;
                Ok(Layout::new([8, 8, 8, 8, 8, 8, 8, b(h.class), b(h.adm), b(h.x), b(h.y), 16, 16], b(h.word)))
            }
            2 => {
                let w = [8, 8, 8, h.counts[0], h.counts[1], h.counts[2], h.counts[3], h.class, h.adm, h.x, h.y, h.word_at, h.cold_at];
                if h.counts.iter().any(|&c| c > 8) || w.iter().any(|&b| b > 32) || !(1..=32).contains(&h.word) {
                    return Err(format!("hot row field widths out of range ({h:?})"));
                }
                Ok(Layout::new(w, h.word))
            }
            _ => Err(format!("layout revision {rev}")),
        }
    }
    /// Bytes the rows of a block of `rows` entries take (its words begin behind them).
    #[inline(always)]
    pub fn rows_len(&self, rows: usize) -> usize {
        (rows * self.row).div_ceil(8)
    }
    /// Bytes `n` word numbers take.
    #[inline(always)]
    pub fn words_len(&self, n: usize) -> usize {
        (n * self.word as usize).div_ceil(8)
    }
}
#[inline(always)]
fn mask(bits: u8) -> u32 {
    if bits == 0 {
        0
    } else {
        u32::MAX >> (32 - bits as u32)
    }
}
/// The 64 bits from bit `bit` of `b` on, of which the low 57 are whole (eight bytes must be readable).
#[inline(always)]
fn load(b: &[u8], bit: usize) -> u64 {
    let at = bit >> 3;
    let chunk: [u8; 8] = b[at..at + 8].try_into().expect("8-byte window");
    u64::from_le_bytes(chunk) >> (bit & 7)
}

/// The words' letter masks (`Shard::masks`).
#[derive(Clone, Copy)]
pub enum Masks<'a> {
    Wide(&'a [u64]),
    Folded(&'a [u32]),
}

/// Writes numbers at a given number of bits each, little-endian bit order (the hot rows and word numbers of a
/// v4 shard).
#[derive(Default)]
pub struct BitWriter {
    pub out: Vec<u8>,
    acc: u64,
    n: u32,
}
impl BitWriter {
    #[inline]
    pub fn push(&mut self, v: u32, bits: u8) {
        assert!(bits <= 32, "bit width {bits} exceeds 32");
        assert!(v as u64 <= mask(bits) as u64, "{v} does not fit in {bits} bits");
        self.acc |= (v as u64) << self.n;
        self.n += bits as u32;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    /// Fills the last byte with zeros.
    pub fn align(&mut self) {
        if self.n > 0 {
            self.out.push(self.acc as u8);
            (self.acc, self.n) = (0, 0);
        }
    }
}

#[derive(Serialize, Deserialize, Default, Clone, Debug)]
pub struct Meta {
    /// ISO country code in lower case, or "world" for the shard of places known everywhere
    pub cc: String,
    pub langs: u64,
    pub built: String,
    pub data_date: String,
    pub sources: Vec<String>,
    pub entries: u64,
    pub words: u64,
    pub strings: u64,
    pub house_numbers: u64,
    /// west, south, east, north in degrees
    pub bbox: [f64; 4],
    /// the point coordinates are counted from, in units
    pub origin: [i32; 2],
    /// country code -> its name, and its names by language
    pub countries: std::collections::BTreeMap<String, std::collections::BTreeMap<String, String>>,
    /// the field widths of the hot rows (v4)
    #[serde(default)]
    pub hot: Hot,
    /// the layout revision of a v4 shard (`V4_REV`); 0 in a v3 shard and in the first v4 shards
    #[serde(default)]
    pub rev: u8,
    /// optional custom `(abbr, canonical)` street-type synonyms loaded via `--street-synonyms` at build time
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub synonyms: Vec<(String, String)>,
    /// optional extra `--name-langs` language codes stored in `Sec::LangNames` at codes `4..=14` (beyond built-in de=1, fr=2, it=3)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub name_langs: Vec<String>,
    /// coordinate scale in units per degree (`0` on legacy shards -> `100_000`; new shards write `10_000_000`)
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub coord_scale: u32,
}

/* ------------------------------------------------------------------------------------------------ varints */

pub fn put(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}
pub fn put_signed(v: i64, out: &mut Vec<u8>) {
    put(((v << 1) ^ (v >> 63)) as u64, out)
}
#[cold]
#[inline(never)]
fn get_slow(b: &[u8], pos: &mut usize) -> u64 {
    let mut v = 0u64;
    let mut shift = 0u32;
    let mut n = 0usize;
    while *pos < b.len() && n < 10 {
        let x = b[*pos];
        *pos += 1;
        n += 1;
        if shift < 64 {
            v |= ((x & 0x7f) as u64) << shift;
        }
        if x < 0x80 {
            return v;
        }
        shift = shift.saturating_add(7);
    }
    v
}
#[inline(always)]
pub fn get(b: &[u8], pos: &mut usize) -> u64 {
    let p = *pos;
    if p < b.len() {
        let x = b[p];
        if x < 0x80 {
            *pos = p + 1;
            return x as u64;
        }
        if p + 1 < b.len() {
            let y = b[p + 1];
            if y < 0x80 {
                *pos = p + 2;
                return ((x & 0x7f) as u64) | ((y as u64) << 7);
            }
        }
        // three to eight bytes: load eight at once, end at the first clear high bit, pack the 7-bit groups
        if let Some(w) = b.get(p..p + 8).and_then(|s| <[u8; 8]>::try_from(s).ok()) {
            let w = u64::from_le_bytes(w);
            let stop = !w & 0x8080_8080_8080_8080;
            if stop != 0 {
                let n = (stop.trailing_zeros() >> 3) + 1;
                let w = w & (u64::MAX >> (64 - 8 * n)) & 0x7f7f_7f7f_7f7f_7f7f;
                let w = (w & 0x007f_007f_007f_007f) | ((w & 0x7f00_7f00_7f00_7f00) >> 1);
                let w = (w & 0x0000_3fff_0000_3fff) | ((w & 0x3fff_0000_3fff_0000) >> 2);
                *pos = p + n as usize;
                return (w & 0x0000_0000_0fff_ffff) | ((w & 0x0fff_ffff_0000_0000) >> 4);
            }
        }
    }
    get_slow(b, pos)
}
#[inline]
pub fn get_signed(b: &[u8], pos: &mut usize) -> i64 {
    let v = get(b, pos);
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

/// Packs `(osm_type, osm_id)` into a `u64` (`0` when absent or out of range).
#[inline]
pub fn pack_osm(osm_type: u8, osm_id: u64) -> u64 {
    if osm_id == 0 || osm_id >= (1u64 << 60) {
        return 0;
    }
    let t: u64 = match osm_type {
        b'N' => 1,
        b'W' => 2,
        b'R' => 3,
        _ => return 0,
    };
    (t << 62) | osm_id
}

/// Unpacks `(osm_type, osm_id)` stored by `pack_osm` (ignoring any builder flag bits in bits 60..62).
#[inline]
pub fn unpack_osm(packed: u64) -> Option<(u8, u64)> {
    let t = match packed >> 62 {
        1 => b'N',
        2 => b'W',
        3 => b'R',
        _ => return None,
    };
    let id = packed & ((1u64 << 60) - 1);
    (id > 0).then_some((t, id))
}

/* ------------------------------------------------------------------------------------------------ writing */

pub struct Writer {
    w: BufWriter<File>,
    pos: u64,
    table: Vec<(u32, u64, u64)>,
    open: Option<(u32, u64)>,
    magic: &'static [u8; 8],
}
const HEADER: u64 = 16 + (N_SEC as u64) * 24;

/// Where sections go: the file, or memory (`Sections`).
#[allow(clippy::len_without_is_empty)]
pub trait SecWrite {
    fn begin(&mut self, s: Sec) -> io::Result<()>;
    fn write(&mut self, b: &[u8]) -> io::Result<()>;
    /// How many bytes the open section has so far.
    fn len(&self) -> u64;
    fn end(&mut self);
    fn section(&mut self, s: Sec, b: &[u8]) -> io::Result<()> {
        self.begin(s)?;
        self.write(b)?;
        self.end();
        Ok(())
    }
    fn section_u32(&mut self, s: Sec, v: &[u32]) -> io::Result<()> {
        self.begin(s)?;
        for x in v {
            self.write(&x.to_le_bytes())?;
        }
        self.end();
        Ok(())
    }
    fn section_u64(&mut self, s: Sec, v: &[u64]) -> io::Result<()> {
        self.begin(s)?;
        for x in v {
            self.write(&x.to_le_bytes())?;
        }
        self.end();
        Ok(())
    }
}

impl SecWrite for Writer {
    fn begin(&mut self, s: Sec) -> io::Result<()> {
        assert!(self.open.is_none());
        let pad = (8 - self.pos % 8) % 8;
        self.w.write_all(&[0u8; 8][..pad as usize])?;
        self.pos += pad;
        self.open = Some((s as u32, self.pos));
        Ok(())
    }
    fn write(&mut self, b: &[u8]) -> io::Result<()> {
        self.pos += b.len() as u64;
        self.w.write_all(b)
    }
    fn len(&self) -> u64 {
        self.pos - self.open.expect("a section is open").1
    }
    fn end(&mut self) {
        let (id, start) = self.open.take().expect("a section is open");
        self.table.push((id, start, self.pos - start));
    }
}

/// Sections built in memory, written later with `Writer::append`.
#[derive(Default)]
pub struct Sections {
    done: Vec<(Sec, Vec<u8>)>,
    open: Option<(Sec, Vec<u8>)>,
}
impl SecWrite for Sections {
    fn begin(&mut self, s: Sec) -> io::Result<()> {
        assert!(self.open.is_none());
        self.open = Some((s, Vec::new()));
        Ok(())
    }
    fn write(&mut self, b: &[u8]) -> io::Result<()> {
        self.open.as_mut().expect("a section is open").1.extend_from_slice(b);
        Ok(())
    }
    fn len(&self) -> u64 {
        self.open.as_ref().expect("a section is open").1.len() as u64
    }
    fn end(&mut self) {
        let s = self.open.take().expect("a section is open");
        self.done.push(s);
    }
}

impl Writer {
    pub fn create(path: &Path) -> io::Result<Writer> {
        let mut w = BufWriter::with_capacity(1 << 20, File::create(path)?);
        w.write_all(&vec![0u8; HEADER as usize])?;
        Ok(Writer { w, pos: HEADER, table: Vec::new(), open: None, magic: MAGIC })
    }
    /// For a shard in the format before (`EntData`, `EntBlocks`).
    pub fn v3(mut self) -> Writer {
        self.magic = MAGIC_V3;
        self
    }
    /// Writes `s` as if its sections had been written here directly.
    pub fn append(&mut self, s: Sections) -> io::Result<()> {
        assert!(s.open.is_none(), "a section is still open");
        for (sec, b) in s.done {
            self.begin(sec)?;
            self.write(&b)?;
            self.end();
        }
        Ok(())
    }
    pub fn finish(mut self) -> io::Result<u64> {
        self.w.flush()?;
        let mut f = self.w.into_inner().map_err(|e| e.into_error())?;
        f.seek(SeekFrom::Start(0))?;
        let mut head = Vec::with_capacity(HEADER as usize);
        head.extend_from_slice(self.magic);
        head.extend_from_slice(&(self.table.len() as u64).to_le_bytes());
        for (id, off, len) in &self.table {
            head.extend_from_slice(&(*id as u64).to_le_bytes());
            head.extend_from_slice(&off.to_le_bytes());
            head.extend_from_slice(&len.to_le_bytes());
        }
        f.write_all(&head)?;
        f.sync_all()?;
        Ok(self.pos)
    }
}

/// Sorted strings, front-coded: the first of every block in full, the others as what they share with the one
/// before and what follows. Returns the offset of every block.
pub fn write_front_coded<S: AsRef<str>>(w: &mut impl SecWrite, sorted: &[S]) -> io::Result<Vec<u32>> {
    let mut blocks = Vec::with_capacity(sorted.len() / FC_BLOCK + 1);
    let mut buf = Vec::with_capacity(256);
    let mut prev: &[u8] = b"";
    for (i, s) in sorted.iter().enumerate() {
        let s = s.as_ref().as_bytes();
        buf.clear();
        if i % FC_BLOCK == 0 {
            let at = w.len();
            assert!(at <= u32::MAX as u64, "string section over 4 GB: split the shard");
            blocks.push(at as u32);
            put(s.len() as u64, &mut buf);
            buf.extend_from_slice(s);
        } else {
            let mut lcp = prev.iter().zip(s).take_while(|(a, b)| a == b).count();
            while lcp > 0 && lcp < s.len() && (s[lcp] & 0xC0) == 0x80 {
                lcp -= 1; // never cut inside a character
            }
            put(lcp as u64, &mut buf);
            put((s.len() - lcp) as u64, &mut buf);
            buf.extend_from_slice(&s[lcp..]);
        }
        w.write(&buf)?;
        prev = s;
    }
    Ok(blocks)
}

/* ------------------------------------------------------------------------------------------------ reading */

/// Stack-backed byte scratch for front-coded decoding: zero heap allocations for strings up to 256 bytes.
struct FcBuf {
    stack: [u8; 256],
    len: usize,
    heap: Vec<u8>,
    on_heap: bool,
}
impl FcBuf {
    #[inline]
    fn new() -> FcBuf {
        FcBuf { stack: [0; 256], len: 0, heap: Vec::new(), on_heap: false }
    }
    #[inline]
    fn clear(&mut self) {
        self.len = 0;
        self.heap.clear();
        self.on_heap = false;
    }
    #[inline]
    fn truncate(&mut self, n: usize) {
        if self.on_heap {
            self.heap.truncate(n.min(self.heap.len()));
        } else {
            self.len = n.min(self.len);
        }
    }
    #[inline]
    fn extend(&mut self, bytes: &[u8]) {
        if !self.on_heap && self.len + bytes.len() <= self.stack.len() {
            self.stack[self.len..self.len + bytes.len()].copy_from_slice(bytes);
            self.len += bytes.len();
            return;
        }
        if !self.on_heap {
            self.heap.clear();
            self.heap.extend_from_slice(&self.stack[..self.len]);
            self.on_heap = true;
        }
        self.heap.extend_from_slice(bytes);
    }
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        if self.on_heap {
            &self.heap
        } else {
            &self.stack[..self.len]
        }
    }
}

/// Two independent 64-bit hashes for a shard's per-word Bloom filter (`tag = 0` for whole words, `1` for 3-char prefixes).
#[inline]
pub fn bloom_hashes(tag: u8, bytes: &[u8]) -> (u64, u64) {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (tag as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut h1 = h ^ (h >> 30);
    h1 = h1.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h1 ^= h1 >> 27;
    h1 = h1.wrapping_mul(0x94d0_49bb_1331_11eb);
    h1 ^= h1 >> 31;
    let mut h2 = h1.wrapping_add(0x9e37_79b9_7f4a_7c15);
    h2 = (h2 ^ (h2 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h2 = (h2 ^ (h2 >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h2 ^= h2 >> 31;
    (h1, h2)
}

/// First three UTF-8 characters of `w`, or `None` if `w` has fewer than three characters.
#[inline]
pub fn prefix3(w: &str) -> Option<&str> {
    let mut it = w.char_indices();
    it.next()?;
    it.next()?;
    it.next()?;
    Some(match it.next() {
        Some((end, _)) => &w[..end],
        None => w,
    })
}

/// A front-coded set of sorted strings, read in place.
#[derive(Clone, Copy)]
pub struct Fc<'a> {
    blocks: &'a [u32],
    data: &'a [u8],
    pub len: u32,
}

impl<'a> Fc<'a> {
    #[inline(always)]
    fn head_bytes(&self, b: usize) -> &'a [u8] {
        let Some(&off) = self.blocks.get(b) else { return b"" };
        let mut p = off as usize;
        let n = get(self.data, &mut p) as usize;
        self.data.get(p..p.saturating_add(n)).unwrap_or(b"")
    }
    /// The string with this number, written into `buf`.
    pub fn get<'b>(&self, id: u32, buf: &'b mut String) -> &'b str {
        buf.clear();
        let b = id as usize / FC_BLOCK;
        let Some(&off) = self.blocks.get(b) else { return "" };
        let mut p = off as usize;
        let n = get(self.data, &mut p) as usize;
        let Some(first) = self.data.get(p..p.saturating_add(n)) else { return "" };
        let mut tmp = FcBuf::new();
        tmp.extend(first);
        p += n;
        for _ in 0..id as usize % FC_BLOCK {
            let lcp = get(self.data, &mut p) as usize;
            let n = get(self.data, &mut p) as usize;
            let Some(rest) = self.data.get(p..p.saturating_add(n)) else { break };
            tmp.truncate(lcp);
            tmp.extend(rest);
            p += n;
        }
        if let Ok(s) = std::str::from_utf8(tmp.as_bytes()) {
            buf.push_str(s);
        }
        buf.as_str()
    }
    pub fn string(&self, id: u32) -> String {
        let mut s = String::new();
        self.get(id, &mut s);
        s
    }
    /// The number of the first string that is not below `s`.
    #[inline]
    pub fn lower_bound(&self, s: &str) -> u32 {
        self.lower_bound_bytes(s.as_bytes())
    }
    /// Exact lookup in one binary search and one stack-buffered block walk (zero heap allocation).
    pub fn find(&self, s: &str) -> Option<u32> {
        let target = s.as_bytes();
        let (mut lo, mut hi) = (0usize, self.blocks.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.head_bytes(mid) <= target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return None;
        }
        let b = lo - 1;
        let start = (b * FC_BLOCK) as u32;
        if start >= self.len {
            return None;
        }
        let end = self.len.min(((b + 1) * FC_BLOCK) as u32);
        let &off = self.blocks.get(b)?;
        let mut p = off as usize;
        let n = get(self.data, &mut p) as usize;
        let first = self.data.get(p..p.saturating_add(n))?;
        match first.cmp(target) {
            std::cmp::Ordering::Equal => return Some(start),
            std::cmp::Ordering::Greater => return None,
            std::cmp::Ordering::Less => {}
        }
        let mut v = FcBuf::new();
        v.extend(first);
        p += n;
        for id in start + 1..end {
            let lcp = get(self.data, &mut p) as usize;
            let n = get(self.data, &mut p) as usize;
            let rest = self.data.get(p..p.saturating_add(n))?;
            v.truncate(lcp);
            v.extend(rest);
            p += n;
            match v.as_bytes().cmp(target) {
                std::cmp::Ordering::Equal => return Some(id),
                std::cmp::Ordering::Greater => return None,
                std::cmp::Ordering::Less => {}
            }
        }
        None
    }
    /// The numbers [lo, hi) of the strings that begin with `p`.
    pub fn prefix_range(&self, p: &str) -> (u32, u32) {
        let pb = p.as_bytes();
        let lo = self.lower_bound_bytes(pb);
        if pb.len() <= 64 {
            let mut end = [0u8; 64];
            let mut len = pb.len();
            end[..len].copy_from_slice(pb);
            // the smallest byte string above everything that begins with p
            while len > 0 {
                len -= 1;
                if end[len] < 0xFF {
                    end[len] += 1;
                    len += 1;
                    break;
                }
            }
            if len == 0 {
                return (lo, self.len);
            }
            let hi = self.lower_bound_bytes(&end[..len]);
            return (lo, hi.max(lo));
        }
        let mut end = pb.to_vec();
        while let Some(last) = end.pop() {
            if last < 0xFF {
                end.push(last + 1);
                break;
            }
        }
        if end.is_empty() {
            return (lo, self.len);
        }
        // (compared as bytes: the bumped end may not be valid text)
        let hi = self.lower_bound_bytes(&end);
        (lo, hi.max(lo))
    }
    fn lower_bound_bytes(&self, s: &[u8]) -> u32 {
        let (mut lo, mut hi) = (0usize, self.blocks.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.head_bytes(mid) <= s {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return 0;
        }
        let b = lo - 1;
        let start = (b * FC_BLOCK) as u32;
        if start >= self.len {
            return self.len;
        }
        let end = self.len.min(((b + 1) * FC_BLOCK) as u32);
        let Some(&off) = self.blocks.get(b) else { return end };
        let mut p = off as usize;
        let n = get(self.data, &mut p) as usize;
        let Some(first) = self.data.get(p..p.saturating_add(n)) else { return end };
        if first >= s {
            return start;
        }
        let mut v = FcBuf::new();
        v.extend(first);
        p += n;
        for id in start + 1..end {
            let lcp = get(self.data, &mut p) as usize;
            let n = get(self.data, &mut p) as usize;
            let Some(rest) = self.data.get(p..p.saturating_add(n)) else { return end };
            v.truncate(lcp);
            v.extend(rest);
            p += n;
            if v.as_bytes() >= s {
                return id;
            }
        }
        end
    }
    /// The strings with these numbers (in ascending order), each given to `each`: the strings of one block are
    /// decoded in one walk, not one walk each.
    pub fn walk(&self, ids: &[u32], buf: &mut String, mut each: impl FnMut(u32, &str)) {
        buf.clear();
        let mut v = FcBuf::new();
        // the string decoded last, and where the next begins
        let mut at: Option<(u32, usize)> = None;
        for &id in ids {
            let (mut cur, mut p) = match at {
                Some((c, p)) if c / FC_BLOCK as u32 == id / FC_BLOCK as u32 && c <= id => (c, p),
                _ => {
                    let b = id as usize / FC_BLOCK;
                    let Some(&off) = self.blocks.get(b) else { continue };
                    let mut p = off as usize;
                    let n = get(self.data, &mut p) as usize;
                    let Some(first) = self.data.get(p..p.saturating_add(n)) else { continue };
                    v.clear();
                    v.extend(first);
                    ((b * FC_BLOCK) as u32, p + n)
                }
            };
            while cur < id {
                let lcp = get(self.data, &mut p) as usize;
                let n = get(self.data, &mut p) as usize;
                let Some(rest) = self.data.get(p..p.saturating_add(n)) else { break };
                v.truncate(lcp);
                v.extend(rest);
                p += n;
                cur += 1;
            }
            at = Some((cur, p));
            if let Ok(s) = std::str::from_utf8(v.as_bytes()) {
                each(id, s);
            }
        }
    }
    /// Every string from `lo` up to `hi` in order, until `each` returns false.
    pub fn scan(&self, lo: u32, hi: u32, buf: &mut String, mut each: impl FnMut(u32, &str) -> bool) {
        let hi = hi.min(self.len);
        if lo >= hi {
            return;
        }
        buf.clear();
        let mut v = FcBuf::new();
        let mut id = (lo as usize / FC_BLOCK * FC_BLOCK) as u32;
        let Some(&off) = self.blocks.get(id as usize / FC_BLOCK) else { return };
        let mut p = off as usize;
        while id < hi {
            if (id as usize).is_multiple_of(FC_BLOCK) {
                let n = get(self.data, &mut p) as usize;
                let Some(first) = self.data.get(p..p.saturating_add(n)) else { return };
                v.clear();
                v.extend(first);
                p += n;
            } else {
                let lcp = get(self.data, &mut p) as usize;
                let n = get(self.data, &mut p) as usize;
                let Some(rest) = self.data.get(p..p.saturating_add(n)) else { return };
                v.truncate(lcp);
                v.extend(rest);
                p += n;
            }
            if id >= lo {
                if let Ok(s) = std::str::from_utf8(v.as_bytes()) {
                    if !each(id, s) {
                        return;
                    }
                }
            }
            id += 1;
        }
    }
}

/// One entry, decoded from its record.
#[derive(Clone, Copy, Default)]
pub struct Ent<'a> {
    /// 0 a place, 1 a street, 2 a named object
    pub kind: u8,
    /// the first extra word is the display name's words written together
    pub joined: bool,
    pub class: u32,
    pub name: u32,
    pub name_en: u32,
    pub adm: u32,
    pub postcode: u32,
    pub street: u32,
    pub hnr: u32,
    /// in units of 1e-5 degrees
    pub x: i32,
    pub y: i32,
    /// west, north, east, south
    pub ext: Option<[i32; 4]>,
    pub imp: u8,
    /// low four bits: what it is as an address (`atype`), bits 4..6: how large a place (`psize`)
    pub rank: u8,
    /// whether the entry carries a postcode (in v4: bit 7 of the stored rank byte)
    pub has_pc: bool,
    pub osm_type: u8,
    pub osm_id: u64,
    /// how many of the name words are the display name's
    pub nw: u8,
    pub nn: u8,
    pub nx: u8,
    /// words of the street a named object stands on
    pub nc: u8,
    toks: &'a [u8],
    /// bits a word number takes in `toks` (v4), 0 for varints (v3)
    tw: u8,
    flags: u8,
    /// whether the fields of the cold record are filled (always in v3)
    cold: bool,
    /// where its cold record begins in its block (v4)
    cold_rel: u32,
    /// byte offset of a street's extent inside `EntHot` (v4, 0 if none)
    ext_off: usize,
    id: u32,
    /// where its house numbers begin; with `nnum` only right once the cold record is read (`Shard::ent_cold`),
    /// before that `nnum` says only whether there are any
    pub num_off: u64,
    pub nnum: u32,
    /// where the OSM ids of its house numbers begin in `NumOsmData` (v4, once the cold record is read), or
    /// `NONE_OFF`: none are stored, or a v3 shard, which finds them by the entry's number (`Shard::num_osm`)
    pub num_osm_off: u64,
}
/// An extent of a v4 shard around the point (`x`, `y`): how far west, with a bit that says whether north, east
/// and south follow (a point's extent is one byte).
#[inline]
fn get_ext(b: &[u8], p: &mut usize, x: i32, y: i32) -> [i32; 4] {
    let v = get(b, p);
    let w = x.wrapping_sub((v >> 1) as i32);
    let (mut n, mut ea, mut s) = (y, x, y);
    if v & 1 != 0 {
        n = n.wrapping_add(get(b, p) as i32);
        ea = ea.wrapping_add(get(b, p) as i32);
        s = s.wrapping_sub(get(b, p) as i32);
    }
    [w, n, ea, s]
}
/// `w` bytes at `at` as a number (little-endian, 1 to 4 bytes; four bytes must be readable).
#[cfg(test)]
#[inline(always)]
fn rd(b: &[u8], at: usize, w: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) & (u32::MAX >> (32 - 8 * w as u32))
}
/// What an entry is as part of an address (Photon's `type`).
pub const ATYPE: [&str; 9] = ["house", "street", "locality", "district", "city", "county", "state", "country", "other"];
pub fn atype(name: &str) -> u8 {
    ATYPE.iter().position(|a| *a == name).unwrap_or(8) as u8
}
/// How large a place is: 0 none, 1 city, 2 town, 3 village, 4 part of a town, 5 an administrative area, 6 other.
pub fn psize(key: &str, value: &str) -> u8 {
    match (key, value) {
        ("place", "city") => 1,
        ("place", "town") => 2,
        ("place", "village") => 3,
        ("place", "suburb" | "borough" | "quarter") => 4,
        ("boundary", "administrative") => 5,
        _ => 6,
    }
}
pub const F_EXT: u8 = 4;
pub const F_NUM: u8 = 8;
pub const F_OSM: u8 = 16;
pub const F_EN: u8 = 32;
pub const F_ADDR: u8 = 64;
pub const F_JOINED: u8 = 128;
/// High bit of the stored `rank` byte in v4: whether the cold record carries a postcode.
pub const R_POSTCODE: u8 = 0x80;

/// Word numbers of `bits` bits each (v4; `toks` holds eight readable bytes past the last one's first).
#[inline(always)]
fn copy_tokens(toks: &[u8], bits: u32, out: &mut [u32]) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let m = mask(bits as u8);
    // (one bounds check for all of them)
    let toks = &toks[..(((n - 1) * bits as usize) >> 3) + 8];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = load(toks, i * bits as usize) as u32 & m;
    }
}

impl Ent<'_> {
    /// Whether the entry carries its own street or house number (`F_ADDR`).
    #[inline(always)]
    pub fn has_addr(&self) -> bool {
        self.flags & F_ADDR != 0
    }
    /// Whether the cold fields (`name`, `postcode`, `osm_id`, etc.) are already decoded.
    #[inline(always)]
    pub fn is_cold_loaded(&self) -> bool {
        self.cold
    }
    /// Its word numbers: names first, then extras, then the words of its street. Returns how many.
    #[inline]
    pub fn tokens(&self, out: &mut [u32; 96]) -> usize {
        let n = (self.nn as usize + self.nx as usize + self.nc as usize).min(96);
        if self.tw != 0 {
            copy_tokens(self.toks, self.tw as u32, &mut out[..n]);
            return n;
        }
        let mut p = 0;
        for slot in out.iter_mut().take(n) {
            *slot = get(self.toks, &mut p) as u32;
        }
        n
    }
    #[inline(always)]
    pub fn lon(&self, unit: f64) -> f64 {
        self.x as f64 / unit
    }
    #[inline(always)]
    pub fn lat(&self, unit: f64) -> f64 {
        self.y as f64 / unit
    }
}

/// The places an entry lies in, kept once for all entries that share them.
pub struct Adm<'a> {
    pub city: u32,
    pub district: u32,
    pub county: u32,
    pub state: u32,
    pub cc: u32,
    /// the neighbourhood or quarter
    pub locality: u32,
    near: &'a [u8],
    far: &'a [u8],
}
impl Adm<'_> {
    /// Word numbers of the city and the district.
    pub fn near(&self, mut each: impl FnMut(u32)) {
        let mut p = 0;
        while p < self.near.len() {
            each(get(self.near, &mut p) as u32)
        }
    }
    /// Word numbers of the county, the state and the country.
    pub fn far(&self, mut each: impl FnMut(u32)) {
        let mut p = 0;
        while p < self.far.len() {
            each(get(self.far, &mut p) as u32)
        }
    }
}

pub struct Class<'a> {
    pub key: u32,
    pub value: u32,
    words: &'a [u8],
}
impl Class<'_> {
    /// Word numbers of what people call this kind of object ("pharmacy", "Apotheke").
    pub fn words(&self, mut each: impl FnMut(u32)) {
        let mut p = 0;
        while p < self.words.len() {
            each(get(self.words, &mut p) as u32)
        }
    }
}

/// One house number of a street.
pub struct Num<'a> {
    /// the leading number ("12" of "12-16"), u32::MAX when it does not begin with one
    pub n: u32,
    /// what follows the leading number ("a", "-16"), or all of it
    pub rest: &'a str,
    pub x: i32,
    pub y: i32,
}
impl Num<'_> {
    pub fn text(&self) -> String {
        if self.n == u32::MAX {
            self.rest.to_string()
        } else {
            format!("{}{}", self.n, self.rest)
        }
    }
}

/// Maximum contiguous bytes coalesced into a single `madvise(MADV_WILLNEED)` call (128 KiB).
#[cfg(any(unix, test))]
const PREFETCH_MAX_BYTES: usize = 128 * 1024;
/// Tick shift in milliseconds (`1 << 9 = 512ms`) for checking major-fault-driven prefetch resets.
/// Under heavy memory pressure (`>= 64` new major faults per tick) the bitmap resets promptly so evicted
/// pages are re-advised; light fault rates wait 16 ticks (~8s), and warm RAM-resident workloads (`0` new
/// major faults) never reset and execute zero `madvise` syscalls indefinitely.
const PREFETCH_TICK_SHIFT: u64 = 9;
const PREFETCH_SLOW_TICKS: u64 = 16;
const PREFETCH_HEAVY_FAULTS: u64 = 64;
/// Shards smaller than this stay resident trivially; skip allocating a prefetch bitmap or issuing `madvise`.
#[cfg(unix)]
const PREFETCH_MIN_FILE: usize = 1 << 20;

/// Detects the OS hardware page shift (`12` for 4 KiB, `14` for 16 KiB, `16` for 64 KiB) once per process
/// with zero `unsafe` and zero extra dependencies so `PrefetchMap` matches OS page alignment everywhere.
#[cfg(unix)]
fn os_page_shift() -> u8 {
    static SHIFT: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *SHIFT.get_or_init(|| {
        #[cfg(target_os = "linux")]
        {
            use std::io::Read as _;
            if let Ok(mut f) = File::open("/proc/self/smaps") {
                let mut buf = [0u8; 1024];
                if let Ok(n) = f.read(&mut buf) {
                    if let Ok(s) = std::str::from_utf8(&buf[..n]) {
                        for line in s.lines() {
                            if let Some(rest) = line.strip_prefix("KernelPageSize:") {
                                if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<usize>().ok()) {
                                    let bytes = kb.saturating_mul(1024);
                                    if bytes.is_power_of_two() {
                                        return (bytes.trailing_zeros() as usize).clamp(12, 16) as u8;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            12
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            14
        }
        #[cfg(not(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))))]
        {
            12
        }
    })
}

/// Process major page fault counter from `/proc/self/stat` (Linux only; returns `None` elsewhere).
fn process_majflt() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
        stat.rsplit_once(')')?.1.split_whitespace().nth(9)?.parse().ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Lock-free per-shard OS-page-aligned recent-page bitmap tracking which mmap regions were recently advised with
/// `MADV_WILLNEED`. Warm lookups perform only a shared read-only `Relaxed` atomic load (zero cache-line
/// bouncing and zero syscalls across worker threads). On Linux, epoch resets are gated on observed process
/// major page faults so 100% RAM-resident workloads avoid periodic `madvise` bursts indefinitely.
struct PrefetchMap {
    bits: Box<[AtomicU64]>,
    shift: u8,
    epoch: AtomicU64,
    last_reset: AtomicU64,
    last_majflt: AtomicU64,
    opened: Instant,
}

impl PrefetchMap {
    fn new(file_len: usize) -> Self {
        #[cfg(unix)]
        let shift = os_page_shift();
        #[cfg(not(unix))]
        let shift = 12u8;
        #[cfg(unix)]
        let bits = if file_len >= PREFETCH_MIN_FILE { Self::alloc_bits(file_len, shift) } else { Box::default() };
        #[cfg(not(unix))]
        let bits = {
            let _ = file_len;
            Box::default()
        };
        let majflt = if bits.is_empty() { 0 } else { process_majflt().unwrap_or(0) };
        Self {
            bits,
            shift,
            epoch: AtomicU64::new(0),
            last_reset: AtomicU64::new(0),
            last_majflt: AtomicU64::new(majflt),
            opened: Instant::now(),
        }
    }

    #[cfg(any(unix, test))]
    fn alloc_bits(file_len: usize, shift: u8) -> Box<[AtomicU64]> {
        let chunks = file_len.div_ceil(1usize << shift);
        let words = chunks.div_ceil(64);
        (0..words).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice()
    }

    #[inline]
    fn is_disabled(&self) -> bool {
        self.bits.is_empty()
    }

    #[inline]
    fn maybe_reset_at_with_faults(&self, now_tick: u64, cur_majflt: impl FnOnce() -> Option<u64>) {
        if self.bits.is_empty() {
            return;
        }
        let prev = self.epoch.load(Ordering::Relaxed);
        if now_tick > prev && self.epoch.compare_exchange(prev, now_tick, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            let since_reset = now_tick.saturating_sub(self.last_reset.load(Ordering::Relaxed));
            match cur_majflt() {
                Some(cur) => {
                    let prev_flt = self.last_majflt.load(Ordering::Relaxed);
                    let delta = cur.saturating_sub(prev_flt);
                    if delta == 0 || (delta < PREFETCH_HEAVY_FAULTS && since_reset < PREFETCH_SLOW_TICKS) {
                        return;
                    }
                    self.last_majflt.fetch_max(cur, Ordering::Relaxed);
                }
                None => {
                    if since_reset < PREFETCH_SLOW_TICKS {
                        return;
                    }
                }
            }
            self.last_reset.fetch_max(now_tick, Ordering::Relaxed);
            for slot in &self.bits {
                slot.store(0, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    fn maybe_reset(&self) {
        if self.bits.is_empty() {
            return;
        }
        let now_tick = (self.opened.elapsed().as_millis() as u64) >> PREFETCH_TICK_SHIFT;
        if now_tick > self.epoch.load(Ordering::Relaxed) {
            self.maybe_reset_at_with_faults(now_tick, process_majflt);
        }
    }

    /// Syncs tick and major-fault baseline after `Shard::warm` finishes so freshly warmed bits are not
    /// immediately wiped on the first query when startup warming spans a tick boundary.
    fn sync_epoch(&self) {
        if self.bits.is_empty() {
            return;
        }
        let now_tick = (self.opened.elapsed().as_millis() as u64) >> PREFETCH_TICK_SHIFT;
        self.epoch.fetch_max(now_tick, Ordering::Relaxed);
        self.last_reset.fetch_max(now_tick, Ordering::Relaxed);
        if let Some(cur) = process_majflt() {
            self.last_majflt.fetch_max(cur, Ordering::Relaxed);
        }
    }

    /// Marks only page chunks completely covered by `[off, off + len)` so partial boundary chunks shared
    /// with cold sections are still eligible for `MADV_WILLNEED`.
    fn mark_range(&self, file_len: usize, off: usize, len: usize) {
        if self.bits.is_empty() || len == 0 || off >= file_len {
            return;
        }
        let end = off.saturating_add(len).min(file_len);
        if end <= off {
            return;
        }
        let shift = self.shift as usize;
        let chunk_bytes = 1usize << shift;
        let c0 = off.div_ceil(chunk_bytes);
        let c1_excl = if end == file_len { file_len.div_ceil(chunk_bytes) } else { end >> shift };
        for c in c0..c1_excl {
            if let Some(slot) = self.bits.get(c >> 6) {
                slot.fetch_or(1u64 << (c & 63), Ordering::Relaxed);
            }
        }
    }

    #[cfg(any(unix, test))]
    #[inline]
    fn flush_run(shift: usize, file_len: usize, rs: usize, run_end: usize, budget: &mut usize, advise: &mut impl FnMut(usize, usize)) {
        if *budget == 0 || rs >= run_end {
            return;
        }
        let chunk_bytes = 1usize << shift;
        let Some(byte_start) = rs.checked_mul(chunk_bytes) else { return };
        if byte_start >= file_len {
            return;
        }
        let byte_end = run_end.checked_mul(chunk_bytes).map_or(file_len, |e| e.min(file_len));
        let byte_len = byte_end.saturating_sub(byte_start);
        if byte_len > 0 {
            *budget -= 1;
            advise(byte_start, byte_len);
        }
    }

    /// Claims up to `PREFETCH_MAX_BYTES` of newly-cold OS-page chunks covering `[off, off + len)` clamped to
    /// `file_len`, invoking `advise(byte_start, byte_len)` for each contiguous claimed run while `*budget > 0`.
    #[cfg(any(unix, test))]
    fn advise_range_with(&self, file_len: usize, off: usize, len: usize, budget: &mut usize, mut advise: impl FnMut(usize, usize)) {
        if self.bits.is_empty() || *budget == 0 || len == 0 || off >= file_len {
            return;
        }
        let end = off.saturating_add(len).min(file_len);
        if end <= off {
            return;
        }
        let shift = self.shift as usize;
        let max_chunks = (PREFETCH_MAX_BYTES >> shift).max(1);
        let c0 = off >> shift;
        let c1 = ((end - 1) >> shift).min(c0.saturating_add(max_chunks - 1));
        let mut run_start: Option<usize> = None;
        let mut run_end: usize = 0;

        for c in c0..=c1 {
            let w = c >> 6;
            let bit = 1u64 << (c & 63);
            let Some(slot) = self.bits.get(w) else { break };
            if (slot.load(Ordering::Relaxed) & bit) != 0 {
                if let Some(rs) = run_start.take() {
                    Self::flush_run(shift, file_len, rs, run_end, budget, &mut advise);
                    if *budget == 0 {
                        return;
                    }
                }
                continue;
            }
            if run_start.is_none() && *budget == 0 {
                return;
            }
            if (slot.fetch_or(bit, Ordering::Relaxed) & bit) != 0 {
                if let Some(rs) = run_start.take() {
                    Self::flush_run(shift, file_len, rs, run_end, budget, &mut advise);
                    if *budget == 0 {
                        return;
                    }
                }
                continue;
            }
            match run_start {
                Some(_) => run_end = c + 1,
                None => {
                    run_start = Some(c);
                    run_end = c + 1;
                }
            }
        }
        if let Some(rs) = run_start {
            Self::flush_run(shift, file_len, rs, run_end, budget, &mut advise);
        }
    }
}

pub struct Shard {
    map: Mmap,
    sec: [(usize, usize); N_SEC],
    pub meta: Meta,
    pub n_ents: u32,
    pub n_words: u32,
    /// entries as hot rows and cold records (`TACHYON\x04`), not as one record each
    pub v4: bool,
    /// where a hot row's fields are (v4)
    hot: Layout,
    /// the file it was opened from: path, inode, size, modification time (seconds and nanoseconds)
    pub ident: (std::path::PathBuf, u64, u64, i64, i64),
    /// `category::tier` per class, filled on first use
    class_tiers: std::sync::OnceLock<Vec<i8>>,
    /// Per-shard 4 KiB recent-page bitmap for batched `madvise(MADV_WILLNEED)` page-cache prefetching
    prefetch: PrefetchMap,
}

/// The sections every question touches: the dictionary and its masks, pairs and lengths, where postings and
/// entries begin, the place words, the grid's keys and the prefix keys (warm start, level 0).
pub const LEVEL0: [Sec; 20] = [
    Sec::EntHotOff,
    Sec::EntColdOff,
    Sec::Meta,
    Sec::DictBlocks,
    Sec::DictData,
    Sec::DictMask,
    Sec::DictLen,
    Sec::DictPairs,
    Sec::PostOff,
    Sec::EntBlocks,
    Sec::AdmOff,
    Sec::AdmWords,
    Sec::AdmMemOff,
    Sec::ClsOff,
    Sec::ClsData,
    Sec::GridKeys,
    Sec::GridOff,
    Sec::PfxKeys,
    Sec::Phon,
    Sec::WordBloom,
];
/// The rest: postings, entries, strings, house numbers, places, the grid, street lines, translated names, house OSM IDs (level 1).
pub const LEVEL1: [Sec; 18] = [
    Sec::PostData,
    Sec::EntData,
    Sec::EntHot,
    Sec::EntCold,
    Sec::StrBlocks,
    Sec::StrData,
    Sec::AdmData,
    Sec::AdmMem,
    Sec::NumData,
    Sec::GridData,
    Sec::PfxIds,
    Sec::Cover,
    Sec::GeomOff,
    Sec::GeomData,
    Sec::LangNames,
    Sec::AdmLangNames,
    Sec::NumOsmOff,
    Sec::NumOsmData,
];

/// Marker trait for primitive little-endian POD integer types safe to reinterpret from aligned byte slices.
/// # Safety
/// Every bit pattern must be valid for `Self` and `Self` must have no padding or interior mutability.
unsafe trait Pod: Copy {}
// SAFETY: Primitive integers have no invalid bit patterns, padding, or interior mutability.
unsafe impl Pod for u8 {}
// SAFETY: Primitive integers have no invalid bit patterns, padding, or interior mutability.
unsafe impl Pod for u32 {}
// SAFETY: Primitive integers have no invalid bit patterns, padding, or interior mutability.
unsafe impl Pod for u64 {}

fn cast<T: Pod>(b: &[u8]) -> &[T] {
    // SAFETY: `T: Pod` guarantees every bit pattern is valid; alignment and trailing bytes are verified below.
    let (a, mid, c) = unsafe { b.align_to::<T>() };
    assert!(a.is_empty() && c.is_empty(), "section not aligned");
    mid
}

fn is_valid_cc(cc: &str) -> bool {
    cc.is_empty() || (cc.len() <= 16 && cc.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_'))
}

/// Stable on-disk identity of a shard file across Unix and Windows for zero-copy reload reuse.
pub fn file_ident(path: &Path, m: &std::fs::Metadata) -> (std::path::PathBuf, u64, u64, i64, i64) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        (path.to_path_buf(), m.ino(), m.len(), m.mtime(), m.mtime_nsec())
    }
    #[cfg(not(unix))]
    {
        let (sec, nsec) = m
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| (d.as_secs() as i64, d.subsec_nanos() as i64))
            .unwrap_or((0, 0));
        (path.to_path_buf(), 0, m.len(), sec, nsec)
    }
}

impl Shard {
    pub fn open(path: &Path) -> Result<Shard, String> {
        if cfg!(target_endian = "big") {
            return Err("shard files are little-endian".into());
        }
        let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut ident = {
            let m = f.metadata().map_err(|e| format!("{}: {e}", path.display()))?;
            file_ident(path, &m)
        };
        // SAFETY: Shard files are immutable read-only index files; callers follow the documented shard threat model.
        let map = unsafe { Mmap::map(&f) }.map_err(|e| format!("{}: {e}", path.display()))?;
        // Disable kernel blind 128 KiB speculative readahead on single-page random mmap faults right after
        // mapping so neither startup (`Meta`/`Cover`) nor tight RAM caps (512M/1G) suffer 32x page-cache
        // pollution; explicit batched `MADV_WILLNEED` prefetching still issues coalesced read-ahead up to
        // 128 KiB where needed, and `Shard::warm` populates in 4 MiB chunks without splitting VMAs.
        #[cfg(unix)]
        let _ = map.advise(memmap2::Advice::Random);
        ident.2 = map.len() as u64;
        if map.len() < 16 || (&map[..8] != MAGIC && &map[..8] != MAGIC_V3 && &map[..8] != MAGIC_LEGACY) {
            return Err(format!("{}: not a shard of this version", path.display()));
        }
        let v4 = &map[..8] == MAGIC;
        let n = usize::try_from(u64::from_le_bytes(map[8..16].try_into().expect("8-byte header count")))
            .map_err(|_| format!("{}: invalid section count", path.display()))?;
        if n > 256 || map.len() < 16 + n * 24 {
            return Err(format!("{}: truncated section table", path.display()));
        }
        let mut sec = [(0usize, 0usize); N_SEC];
        for i in 0..n {
            let at = 16 + i * 24;
            let f = |k: usize| {
                usize::try_from(u64::from_le_bytes(map[at + k * 8..at + k * 8 + 8].try_into().expect("8-byte section field")))
                    .map_err(|_| format!("{}: section field overflows usize", path.display()))
            };
            let (id, off, len) = (f(0)?, f(1)?, f(2)?);
            if !off.checked_add(len).is_some_and(|end| end <= map.len()) {
                return Err(format!("{}: a section lies outside the file", path.display()));
            }
            if id < N_SEC {
                sec[id] = (off, len);
            }
        }
        for s in [
            Sec::StrBlocks,
            Sec::DictBlocks,
            Sec::PostOff,
            Sec::AdmOff,
            Sec::ClsOff,
            Sec::GridKeys,
            Sec::GridOff,
            Sec::PfxIds,
            Sec::AdmMemOff,
        ] {
            let (off, len) = sec[s as usize];
            if off % 4 != 0 || len % 4 != 0 {
                return Err(format!("{}: section {:?} not aligned to 4 bytes", path.display(), s));
            }
        }
        for s in [
            Sec::DictMask,
            Sec::DictPairs,
            Sec::EntBlocks,
            Sec::Phon,
            Sec::AdmWords,
            Sec::GeomOff,
            Sec::LangNames,
            Sec::AdmLangNames,
            Sec::NumOsmOff,
            Sec::EntHotOff,
            Sec::EntColdOff,
        ] {
            let (off, len) = sec[s as usize];
            if off % 8 != 0 || len % 8 != 0 {
                return Err(format!("{}: section {:?} not aligned to 8 bytes", path.display(), s));
            }
        }
        let (_, cov_len) = sec[Sec::Cover as usize];
        if cov_len != 0 && cov_len < 360 * 180 / 8 {
            return Err(format!("{}: coverage section truncated ({cov_len} bytes)", path.display()));
        }
        let (o, l) = sec[Sec::Meta as usize];
        let mut meta: Meta = serde_json::from_slice(&map[o..o + l]).map_err(|e| format!("{}: {e}", path.display()))?;
        if !is_valid_cc(&meta.cc) {
            return Err(format!("{}: invalid shard country code", path.display()));
        }
        if meta.synonyms.len() > crate::text::MAX_SYNONYMS {
            return Err(format!("{}: too many custom synonyms ({})", path.display(), meta.synonyms.len()));
        }
        if !meta.synonyms.is_empty() {
            meta.synonyms.sort_by(|a, b| a.0.cmp(&b.0));
            meta.synonyms.dedup_by(|a, b| a.0 == b.0);
        }
        let n_ents = u32::try_from(meta.entries).map_err(|_| format!("{}: meta.entries overflows u32", path.display()))?;
        let n_words = u32::try_from(meta.words).map_err(|_| format!("{}: meta.words overflows u32", path.display()))?;
        let _n_strs = u32::try_from(meta.strings).map_err(|_| format!("{}: meta.strings overflows u32", path.display()))?;
        if v4 && !(V4_REV_MIN..=V4_REV).contains(&meta.rev) {
            return Err(format!(
                "{}: a format 4 shard of layout revision {}, this version reads revisions {V4_REV_MIN} to {V4_REV}: build it again",
                path.display(),
                meta.rev
            ));
        }
        if !matches!(meta.coord_scale, 0 | 100_000 | COORD_SCALE_E7) {
            return Err(format!("{}: unsupported coordinate scale {}", path.display(), meta.coord_scale));
        }
        let hot = if v4 { Layout::of(&meta.hot, meta.rev).map_err(|e| format!("{}: {e}", path.display()))? } else { Layout::default() };
        let prefetch = PrefetchMap::new(map.len());
        let shard = Shard { map, sec, meta, n_ents, n_words, v4, hot, ident, class_tiers: std::sync::OnceLock::new(), prefetch };
        shard.validate_tables(path)?;
        Ok(shard)
    }
    /// O(1) structural validation run on `Shard::open`: checks every section length against `meta` counts
    /// without paging in hundreds of megabytes of offset tables during cold start. Runtime accessors bounds-check
    /// every offset on read; call `verify_tables` for an offline linear integrity scrub.
    fn validate_tables(&self, path: &Path) -> Result<(), String> {
        let nw = self.n_words as usize;
        let ne = self.n_ents as usize;
        let pairs_len = cast::<u64>(self.s(Sec::DictPairs)).len();
        let masks_len = match self.masks() {
            Masks::Wide(m) => m.len(),
            Masks::Folded(m) => m.len(),
        };
        if masks_len < nw || (pairs_len != 0 && pairs_len < nw) || self.s(Sec::DictLen).len() < nw {
            return Err(format!("{}: word metadata sections shorter than meta.words ({nw})", path.display()));
        }
        let post_need = if nw > 0 { nw + 1 } else { 0 };
        let post_len = cast::<u32>(self.s(Sec::PostOff)).len();
        if post_len < post_need {
            return Err(format!("{}: PostOff truncated ({post_len} < {post_need})", path.display()));
        }
        let n_strs = self.meta.strings as usize;
        if cast::<u32>(self.s(Sec::DictBlocks)).len() > nw.div_ceil(FC_BLOCK) {
            return Err(format!("{}: DictBlocks exceeds meta.words", path.display()));
        }
        if cast::<u32>(self.s(Sec::StrBlocks)).len() > n_strs.div_ceil(FC_BLOCK) {
            return Err(format!("{}: StrBlocks exceeds meta.strings", path.display()));
        }
        let pfx_n = self.s(Sec::PfxKeys).len() / PFX_KEY;
        let pfx_ids_len = cast::<u32>(self.s(Sec::PfxIds)).len();
        if pfx_n.checked_mul(PFX_TOP).is_none_or(|need| pfx_ids_len < need) {
            return Err(format!("{}: PfxIds shorter than PfxKeys", path.display()));
        }
        let n_grid = cast::<u32>(self.s(Sec::GridKeys)).len();
        let grid_need = if n_grid > 0 { n_grid + 1 } else { 0 };
        let grid_len = cast::<u32>(self.s(Sec::GridOff)).len();
        if grid_len < grid_need {
            return Err(format!("{}: GridOff truncated ({grid_len} < {grid_need})", path.display()));
        }
        if self.v4 {
            let need = ne.div_ceil(HOT_BLOCK);
            let hot_n = cast::<u64>(self.s(Sec::EntHotOff)).len();
            let cold_n = cast::<u64>(self.s(Sec::EntColdOff)).len();
            if hot_n != need || cold_n != need {
                return Err(format!("{}: EntHotOff/EntColdOff length mismatch ({need})", path.display()));
            }
        } else {
            let need = ne.div_ceil(ENT_BLOCK);
            let ent_n = cast::<u64>(self.s(Sec::EntBlocks)).len();
            if ent_n < need {
                return Err(format!("{}: EntBlocks truncated ({ent_n} < {need})", path.display()));
            }
        }
        Ok(())
    }
    /// Full offline linear integrity check: verifies that every offset table in the shard is monotonic, within
    /// its data section, and matches `meta` counts.
    pub fn verify_tables(&self, path: &Path) -> Result<(), String> {
        self.validate_tables(path)?;
        let check_u32 = |name: &str, off_sec: Sec, data_sec: Sec, min_len: usize| -> Result<(), String> {
            let offs: &[u32] = cast(self.s(off_sec));
            let dlen = self.s(data_sec).len();
            if offs.len() < min_len {
                return Err(format!("{}: {name} truncated ({} < {min_len})", path.display(), offs.len()));
            }
            if offs.is_empty() {
                return Ok(());
            }
            let mut prev = 0u32;
            for &v in offs {
                if v < prev || (v as usize) > dlen {
                    return Err(format!("{}: {name} has out-of-bounds or non-monotonic offset ({v} vs {prev}/{dlen})", path.display()));
                }
                prev = v;
            }
            Ok(())
        };
        let nw = self.n_words as usize;
        let ne = self.n_ents as usize;
        check_u32("PostOff", Sec::PostOff, Sec::PostData, if nw > 0 { nw + 1 } else { 0 })?;
        check_u32("AdmOff", Sec::AdmOff, Sec::AdmData, 0)?;
        check_u32("AdmMemOff", Sec::AdmMemOff, Sec::AdmMem, 0)?;
        check_u32("ClsOff", Sec::ClsOff, Sec::ClsData, 0)?;
        check_u32("StrBlocks", Sec::StrBlocks, Sec::StrData, 0)?;
        check_u32("DictBlocks", Sec::DictBlocks, Sec::DictData, 0)?;
        let n_grid = cast::<u32>(self.s(Sec::GridKeys)).len();
        check_u32("GridOff", Sec::GridOff, Sec::GridData, if n_grid > 0 { n_grid + 1 } else { 0 })?;
        let check_u64 = |name: &str, off_sec: Sec, data_sec: Sec, need: usize, tail: u64| -> Result<(), String> {
            let offs: &[u64] = cast(self.s(off_sec));
            let dlen = self.s(data_sec).len() as u64;
            if offs.len() < need {
                return Err(format!("{}: {name} truncated ({} < {need})", path.display(), offs.len()));
            }
            let mut prev = 0u64;
            for &v in offs {
                if v < prev || v.checked_add(tail).is_none_or(|end| end > dlen) {
                    return Err(format!("{}: {name} offset out of bounds ({v} > {dlen})", path.display()));
                }
                prev = v;
            }
            Ok(())
        };
        if self.v4 {
            let need = ne.div_ceil(HOT_BLOCK);
            check_u64("EntHotOff", Sec::EntHotOff, Sec::EntHot, need, 0)?;
            check_u64("EntColdOff", Sec::EntColdOff, Sec::EntCold, need, 0)?;
            // (every block's rows lie inside the section, with eight more bytes for the last field's load)
            let hot_len = self.s(Sec::EntHot).len();
            for (blk, &at) in cast::<u64>(self.s(Sec::EntHotOff)).iter().take(need).enumerate() {
                let rows = (ne - blk * HOT_BLOCK).min(HOT_BLOCK);
                let ok = usize::try_from(at)
                    .ok()
                    .and_then(|base| base.checked_add(self.hot.rows_len(rows)))
                    .and_then(|end| end.checked_add(8))
                    .is_some_and(|end| end <= hot_len);
                if !ok {
                    return Err(format!("{}: EntHot truncated in block {blk}", path.display()));
                }
            }
        } else {
            check_u64("EntBlocks", Sec::EntBlocks, Sec::EntData, ne.div_ceil(ENT_BLOCK), 0)?;
        }
        let geom_len = self.s(Sec::GeomData).len();
        let mut prev = None;
        for &entry in cast::<u64>(self.s(Sec::GeomOff)) {
            if (entry & 0xffff_ffff) as usize > geom_len {
                return Err(format!("{}: GeomOff offset out of bounds", path.display()));
            }
            // (v4: one entry a block of streets, found by its first street: the blocks are in order)
            if self.v4 && prev.is_some_and(|p: u64| p >> 32 >= entry >> 32 || p & 0xffff_ffff > entry & 0xffff_ffff) {
                return Err(format!("{}: GeomOff blocks out of order", path.display()));
            }
            prev = Some(entry);
        }
        let num_osm_len = self.s(Sec::NumOsmData).len();
        for &entry in cast::<u64>(self.s(Sec::NumOsmOff)) {
            if (entry & 0xffff_ffff) as usize > num_osm_len {
                return Err(format!("{}: NumOsmOff offset out of bounds", path.display()));
            }
        }
        Ok(())
    }
    /// Reads the sections of a warm level into memory, in file order, at most `budget` bytes (it is lowered by
    /// what was read). Returns the bytes read. The pages are read ahead in large pieces, which a disk does far
    /// faster than the single pages a cold search faults in one after the other.
    pub fn warm(&self, level: u8, budget: &mut usize) -> usize {
        let secs: &[Sec] = if level == 0 { &LEVEL0 } else { &LEVEL1 };
        let mut ranges: Vec<(usize, usize)> = secs.iter().map(|&s| self.sec[s as usize]).filter(|r| r.1 > 0).collect();
        ranges.sort_unstable();
        let mut done = 0;
        let mut span: Option<(usize, usize)> = None;
        let file_len = self.map.len();
        const PIECE: usize = 4 << 20;
        for (off, len) in ranges {
            // (from the start of the page that holds the section's first byte)
            let (start, end) = (off & !4095, off + len);
            let mut at = start;
            while at < end {
                if *budget == 0 {
                    if let Some((s0, s1)) = span {
                        self.prefetch.mark_range(file_len, s0, s1.saturating_sub(s0));
                    }
                    self.prefetch.sync_epoch();
                    return done;
                }
                let n = (end - at).min(PIECE).min(*budget);
                // `Shard::open` sets `MADV_RANDOM` (`VM_RAND_READ`) to stop 128 KiB speculative readahead on
                // single-page random faults, which also suppresses synchronous readahead inside Linux
                // `MADV_POPULATE_READ`. Issue batched 256 KiB `MADV_WILLNEED` calls first (`force_page_cache_ra`
                // ignores `VM_RAND_READ` without splitting VMAs), then populate/touch the pages.
                #[cfg(unix)]
                for ra in (at..at + n).step_by(256 << 10) {
                    let _ = self.map.advise_range(memmap2::Advice::WillNeed, ra, (at + n - ra).min(256 << 10));
                }
                #[cfg(target_os = "linux")]
                let populated = self.map.advise_range(memmap2::Advice::PopulateRead, at, n).is_ok();
                #[cfg(not(target_os = "linux"))]
                let populated = false;
                if !populated {
                    let mut sum = 0u8;
                    for p in (at..at + n).step_by(4096) {
                        // SAFETY: `p` is within `at..at + n <= end <= self.map.len()`, so `&self.map[p]` is a valid mapped byte.
                        sum = sum.wrapping_add(unsafe { std::ptr::read_volatile(&self.map[p]) });
                    }
                    std::hint::black_box(sum);
                }
                let piece_end = at.saturating_add(n);
                match span {
                    Some((s0, s1)) if at <= s1 => span = Some((s0, s1.max(piece_end))),
                    Some((s0, s1)) => {
                        self.prefetch.mark_range(file_len, s0, s1.saturating_sub(s0));
                        span = Some((at, piece_end));
                    }
                    None => span = Some((at, piece_end)),
                }
                at += n;
                done += n;
                *budget -= n;
            }
        }
        if let Some((s0, s1)) = span {
            self.prefetch.mark_range(file_len, s0, s1.saturating_sub(s0));
        }
        self.prefetch.sync_epoch();
        done
    }
    /// Advances the per-shard recent-page prefetch epoch (every 8 seconds) so pages evicted under memory
    /// pressure are re-advised while warm queries execute zero syscalls.
    #[inline]
    pub fn begin_prefetch(&self) {
        self.prefetch.maybe_reset();
    }
    /// Advises the OS page cache (`MADV_WILLNEED`) for up to 128 KiB of newly-cold 4 KiB chunks covering
    /// `[off, off + len)`, decrementing `*budget` once per issued syscall.
    #[inline]
    pub fn prefetch_range(&self, off: usize, len: usize, budget: &mut usize) {
        #[cfg(unix)]
        self.prefetch.advise_range_with(self.map.len(), off, len, budget, |start, n| {
            let _ = self.map.advise_range(memmap2::Advice::WillNeed, start, n);
        });
        #[cfg(not(unix))]
        {
            let _ = (off, len, budget);
        }
    }
    /// Batches `MADV_WILLNEED` for the posting lists of `ids` and contiguous prefix word range `[lo, hi)`.
    pub fn prefetch_postings(&self, ids: &[(u32, f32)], range: (u32, u32), budget: &mut usize) {
        if self.prefetch.is_disabled() || *budget == 0 {
            return;
        }
        let (sec_off, sec_len) = self.sec[Sec::PostData as usize];
        if sec_len == 0 {
            return;
        }
        let post_off = self.post_off();
        for &(id, _) in ids.iter().take(16) {
            let i = id as usize;
            if let (Some(&a), Some(&b)) = (post_off.get(i), i.checked_add(1).and_then(|j| post_off.get(j))) {
                let (a, b) = (a as usize, b as usize);
                if b > a && a < sec_len {
                    self.prefetch_range(sec_off.saturating_add(a), (b - a).min(sec_len - a), budget);
                    if *budget == 0 {
                        return;
                    }
                }
            }
        }
        if range.1 > range.0 {
            if let (Some(&a), Some(&b)) = (post_off.get(range.0 as usize), post_off.get(range.1 as usize)) {
                let (a, b) = (a as usize, b as usize);
                if b > a && a < sec_len {
                    self.prefetch_range(sec_off.saturating_add(a), (b - a).min(sec_len - a), budget);
                }
            }
        }
    }
    /// Batches `MADV_WILLNEED` for the admin-member posting lists of `places`.
    pub fn prefetch_adm_members(&self, places: &[u32], budget: &mut usize) {
        if self.prefetch.is_disabled() || *budget == 0 || places.is_empty() {
            return;
        }
        let (sec_off, sec_len) = self.sec[Sec::AdmMem as usize];
        if sec_len == 0 {
            return;
        }
        let adm_off: &[u32] = cast(self.s(Sec::AdmMemOff));
        for &adm in places.iter().take(16) {
            let i = adm as usize;
            if let (Some(&a), Some(&b)) = (adm_off.get(i), i.checked_add(1).and_then(|j| adm_off.get(j))) {
                let (a, b) = (a as usize, b as usize);
                if b > a && a < sec_len {
                    self.prefetch_range(sec_off.saturating_add(a), (b - a).min(sec_len - a), budget);
                    if *budget == 0 {
                        return;
                    }
                }
            }
        }
    }
    /// Batches `MADV_WILLNEED` for up to 128 distinct hot/entry blocks referenced by `cands` before scoring,
    /// turning serialized random page faults into parallel NVMe/SSD read-ahead.
    pub fn prefetch_ent_blocks(&self, cands: &[u32], budget: &mut usize) {
        if self.prefetch.is_disabled() || *budget == 0 || cands.is_empty() {
            return;
        }
        let (sec_off, sec_len, offs, blk_size): (usize, usize, &[u64], usize) = if self.v4 {
            let (o, l) = self.sec[Sec::EntHot as usize];
            (o, l, cast(self.s(Sec::EntHotOff)), HOT_BLOCK)
        } else {
            let (o, l) = self.sec[Sec::EntData as usize];
            (o, l, cast(self.s(Sec::EntBlocks)), ENT_BLOCK)
        };
        self.prefetch_blocks_in(cands, sec_off, sec_len, offs, blk_size, budget);
    }
    /// Batches `MADV_WILLNEED` for v4 `EntCold` blocks referenced by `cands` on numeric queries where
    /// candidates decode postcodes/house numbers, turning serialized cold-record faults into parallel read-ahead.
    pub fn prefetch_ent_cold_blocks(&self, cands: &[u32], budget: &mut usize) {
        if !self.v4 || self.prefetch.is_disabled() || *budget == 0 || cands.is_empty() {
            return;
        }
        let (sec_off, sec_len) = self.sec[Sec::EntCold as usize];
        self.prefetch_blocks_in(cands, sec_off, sec_len, cast(self.s(Sec::EntColdOff)), HOT_BLOCK, budget);
    }
    fn prefetch_blocks_in(&self, cands: &[u32], sec_off: usize, sec_len: usize, offs: &[u64], blk_size: usize, budget: &mut usize) {
        if sec_len == 0 || offs.is_empty() {
            return;
        }
        let mut last_blk = usize::MAX;
        let mut seen_blks = 0usize;
        for &id in cands.iter().take(512) {
            if id >= self.n_ents {
                continue;
            }
            let blk = id as usize / blk_size;
            if blk == last_blk {
                continue;
            }
            last_blk = blk;
            seen_blks += 1;
            if seen_blks > 128 {
                break;
            }
            let Some(&a64) = offs.get(blk) else { continue };
            let Ok(a) = usize::try_from(a64) else { continue };
            if a >= sec_len {
                continue;
            }
            let b = blk.checked_add(1).and_then(|j| offs.get(j)).and_then(|&v| usize::try_from(v).ok()).unwrap_or(sec_len).min(sec_len);
            let len = b.saturating_sub(a).max(1);
            self.prefetch_range(sec_off.saturating_add(a), len, budget);
            if *budget == 0 {
                break;
            }
        }
    }
    /// Batches `MADV_WILLNEED` for `GridData` buckets on perimeter ring `r` around grid cell `(cx, cy)` before
    /// walking reverse-geocoding candidates on that ring.
    pub fn prefetch_grid_ring(&self, cx: i32, cy: i32, r: i32, rings_x: i32, rings_y: i32, budget: &mut usize) {
        if self.prefetch.is_disabled() || *budget == 0 || !(0..=48).contains(&r) || rings_x < 0 || rings_y < 0 {
            return;
        }
        let (sec_off, sec_len) = self.sec[Sec::GridData as usize];
        if sec_len == 0 {
            return;
        }
        let keys: &[u32] = cast(self.s(Sec::GridKeys));
        let off: &[u32] = cast(self.s(Sec::GridOff));
        if keys.is_empty() {
            return;
        }
        let cell = self.cell_units();
        let (ox, oy) = (self.meta.origin[0].div_euclid(cell), self.meta.origin[1].div_euclid(cell));
        let mut visited = 0usize;
        const MAX_VISITED: usize = 256;
        let mut advise_bucket = |i: usize, budget: &mut usize| -> bool {
            visited += 1;
            if visited > MAX_VISITED {
                return false;
            }
            if let (Some(&a), Some(&b)) = (off.get(i), i.checked_add(1).and_then(|j| off.get(j))) {
                let (a, b) = (a as usize, b as usize);
                if b > a && a < sec_len {
                    self.prefetch_range(sec_off.saturating_add(a), (b - a).min(sec_len - a), budget);
                }
            }
            *budget > 0
        };
        let max_dx = r.min(rings_x);
        for dx in -max_dx..=max_dx {
            let wx = wrap_grid_x(cx.saturating_add(dx)).saturating_sub(ox);
            if !(0..65536).contains(&wx) {
                continue;
            }
            if dx.abs() == r {
                let ry = r.min(rings_y);
                let y0 = cy.saturating_sub(ry).saturating_sub(oy).max(0);
                let y1 = cy.saturating_add(ry).saturating_sub(oy).min(65535);
                if y0 > y1 {
                    continue;
                }
                let lo_key = (wx as u32) << 16 | y0 as u32;
                let hi_key = (wx as u32) << 16 | y1 as u32;
                let mut i = keys.partition_point(|&k| k < lo_key);
                while i < keys.len() && keys[i] <= hi_key {
                    if !advise_bucket(i, budget) {
                        return;
                    }
                    i += 1;
                }
            } else if r <= rings_y {
                for dy in [-r, r] {
                    let wy = cy.saturating_add(dy).saturating_sub(oy);
                    if !(0..65536).contains(&wy) {
                        continue;
                    }
                    let key = (wx as u32) << 16 | wy as u32;
                    if let Ok(i) = keys.binary_search(&key) {
                        if !advise_bucket(i, budget) {
                            return;
                        }
                    }
                }
            }
        }
    }
    #[inline]
    fn s(&self, s: Sec) -> &[u8] {
        let (o, l) = self.sec[s as usize];
        &self.map[o..o + l]
    }
    pub fn file_len(&self) -> usize {
        self.map.len()
    }
    pub fn section_sizes(&self) -> Vec<(u32, usize)> {
        (1..N_SEC).map(|i| (i as u32, self.sec[i].1)).collect()
    }
    /// Effective language bitmask for query normalization: includes the shard's built-in `meta.langs` plus
    /// expand-only street abbreviation rules for `meta.cc` so existing shards built with `langs = 0` work
    /// without rebuilding (#45).
    #[inline]
    pub fn effective_langs(&self) -> u64 {
        self.meta.langs | (crate::text::country_langs(&self.meta.cc) & crate::text::EXPAND_ONLY_LANGS)
    }
    /// Whether `w` is a canonical target of a custom `--street-synonyms` entry in this shard.
    #[inline]
    pub fn is_custom_synonym_target(&self, w: &str) -> bool {
        !self.meta.synonyms.is_empty() && self.meta.synonyms.iter().any(|(_, to)| to == w)
    }
    pub fn strs(&self) -> Fc<'_> {
        Fc { blocks: cast(self.s(Sec::StrBlocks)), data: self.s(Sec::StrData), len: self.meta.strings as u32 }
    }
    pub fn dict(&self) -> Fc<'_> {
        Fc { blocks: cast(self.s(Sec::DictBlocks)), data: self.s(Sec::DictData), len: self.n_words }
    }
    pub fn str(&self, id: u32) -> Option<String> {
        (id != NONE).then(|| self.strs().string(id))
    }
    /// Per word, which letters it has (`text::mask`): 64 bits, or folded onto 32 (`text::fold_mask`) in a v4
    /// shard of layout revision 2.
    pub fn masks(&self) -> Masks<'_> {
        if self.v4 && self.meta.rev >= 2 {
            Masks::Folded(cast(self.s(Sec::DictMask)))
        } else {
            Masks::Wide(cast(self.s(Sec::DictMask)))
        }
    }
    pub fn lens(&self) -> &[u8] {
        self.s(Sec::DictLen)
    }
    /// Per word, which pairs of neighbouring letters it has (64 bits, several pairs a bit).
    pub fn pairs(&self) -> &[u64] {
        cast(self.s(Sec::DictPairs))
    }
    /// The place tuples that carry a word in their town, district, county, state or country.
    pub fn adm_with(&self, lo: u32, hi: u32) -> &[u64] {
        let v: &[u64] = cast(self.s(Sec::AdmWords));
        let a = v.partition_point(|x| ((x >> 32) as u32) < lo);
        let b = a + v[a..].partition_point(|x| ((x >> 32) as u32) < hi);
        &v[a..b]
    }
    /// How many bytes the list of a place tuple's entries takes.
    pub fn adm_member_bytes(&self, adm: u32) -> usize {
        let off: &[u32] = cast(self.s(Sec::AdmMemOff));
        let i = adm as usize;
        match (off.get(i), off.get(i + 1)) {
            (Some(&a), Some(&b)) => b.saturating_sub(a) as usize,
            _ => 0,
        }
    }
    /// Hoisted `(adm_mem_off, adm_mem_data)` slices for fast place-member walks in `search::gather`.
    #[inline]
    pub fn adm_mem_slices(&self) -> (&[u32], &[u8]) {
        (cast(self.s(Sec::AdmMemOff)), self.s(Sec::AdmMem))
    }
    /// Walks the entries that lie in a place tuple using pre-fetched slices.
    #[inline]
    pub fn walk_adm_members_raw(off: &[u32], data: &[u8], adm: u32, mut each: impl FnMut(u32)) {
        let i = adm as usize;
        let (Some(&a), Some(&b_end)) = (off.get(i), off.get(i + 1)) else { return };
        let Some(b) = data.get(a as usize..b_end as usize) else { return };
        let (mut p, mut id) = (0, 0u32);
        while p < b.len() {
            id = id.wrapping_add(get(b, &mut p) as u32);
            each(id);
        }
    }
    /// The entries that lie in a place tuple, in rank order.
    pub fn adm_members(&self, adm: u32, each: impl FnMut(u32)) {
        let (off, data) = self.adm_mem_slices();
        Self::walk_adm_members_raw(off, data, adm, each);
    }
    fn post_off(&self) -> &[u32] {
        cast(self.s(Sec::PostOff))
    }
    /// Hoisted `(post_off, post_data)` slices for monomorphized posting walks in `search::gather`.
    #[inline]
    pub fn post_slices(&self) -> (&[u32], &[u8]) {
        (cast(self.s(Sec::PostOff)), self.s(Sec::PostData))
    }
    /// Walks word `w`'s postings using pre-fetched slices without repeated section lookups.
    #[inline(always)]
    pub fn walk_postings_raw(off: &[u32], data: &[u8], w: u32, mut each: impl FnMut(u32) -> bool) -> bool {
        let i = w as usize;
        let (Some(&a), Some(&b_end)) = (off.get(i), off.get(i + 1)) else { return true };
        let Some(b) = data.get(a as usize..b_end as usize) else { return true };
        if b.is_empty() {
            return true;
        }
        let mut pos = 0;
        let left = get(b, &mut pos) as u32;
        let mut last = 0u32;
        for _ in 0..left {
            if pos >= b.len() {
                break;
            }
            last = last.wrapping_add(get(b, &mut pos) as u32);
            if !each(last) {
                return false;
            }
        }
        true
    }
    /// How many bytes the posting lists of the words [lo, hi) take: a quick measure of how common they are.
    pub fn post_bytes(&self, lo: u32, hi: u32) -> usize {
        if lo >= hi {
            return 0;
        }
        let o = self.post_off();
        match (o.get(lo as usize), o.get(hi as usize)) {
            (Some(&a), Some(&b)) => b.saturating_sub(a) as usize,
            _ => 0,
        }
    }
    /// The entries that carry this word, most important first.
    pub fn postings(&self, w: u32) -> Postings<'_> {
        let o = self.post_off();
        let i = w as usize;
        let b = match (o.get(i), o.get(i + 1)) {
            (Some(&a), Some(&b_end)) => self.s(Sec::PostData).get(a as usize..b_end as usize).unwrap_or(&[]),
            _ => &[],
        };
        let mut pos = 0;
        let left = if b.is_empty() { 0 } else { (get(b, &mut pos) as usize).min(b.len().saturating_sub(pos)) as u32 };
        Postings { b, pos, left, last: 0 }
    }
    /// Entry `id` with every field.
    pub fn ent(&self, id: u32) -> Ent<'_> {
        if let Some(h) = self.hot_view() {
            let mut e = h.ent_hot(id, None).0;
            if e.ext_off != 0 {
                e.ext = h.street_ext(&e);
            }
            self.ent_cold(&mut e);
            return e;
        }
        let mut cur = (usize::MAX, 0, 0);
        self.ent_raw(id, None, &mut cur).0
    }
    /// Hoisted view over v4 hot rows so tight scoring/reverse loops avoid repeated section lookups and casts.
    #[inline]
    pub fn hot_view(&self) -> Option<HotView<'_>> {
        if !self.v4 {
            return None;
        }
        Some(HotView {
            offs: cast(self.s(Sec::EntHotOff)),
            data: self.s(Sec::EntHot),
            n_ents: self.n_ents as usize,
            origin: self.meta.origin,
            l: self.hot,
        })
    }
    /// Where a v4 shard's hot row fields are (all 0 in a v3 shard).
    pub fn hot_layout(&self) -> &Layout {
        &self.hot
    }
    /// Decodes a street's extent lazily (already present in v3; read from `EntHot` on demand in v4).
    #[inline]
    pub fn street_ext(&self, e: &Ent<'_>) -> Option<[i32; 4]> {
        if let Some(ext) = e.ext {
            return Some(ext);
        }
        if self.v4 && e.ext_off != 0 {
            let mut p = e.ext_off;
            return Some(get_ext(self.s(Sec::EntHot), &mut p, e.x, e.y));
        }
        None
    }
    /// The entry's display-name string id, reading only its hot row's cold offset and the first varint of its
    /// cold record in v4 (avoiding full entry/token/cold decoding during hit deduplication).
    #[inline]
    pub fn ent_name(&self, id: u32) -> u32 {
        if id >= self.n_ents {
            return NONE;
        }
        if !self.v4 {
            return self.ent(id).name;
        }
        let hot_offs: &[u64] = cast(self.s(Sec::EntHotOff));
        let hot_data = self.s(Sec::EntHot);
        let (blk, idx) = (id as usize / HOT_BLOCK, id as usize % HOT_BLOCK);
        let Some(&base_u64) = hot_offs.get(blk) else { return NONE };
        let Ok(base) = usize::try_from(base_u64) else { return NONE };
        let l = &self.hot;
        let bit = idx * l.row + l.at[hf::COLD_AT] as usize;
        let Some(blk_data) = hot_data.get(base..) else { return NONE };
        if (bit >> 3).saturating_add(8) > blk_data.len() {
            return NONE;
        }
        let cold_rel = (load(blk_data, bit) as u32 & l.mask[hf::COLD_AT]) as usize;
        let cold_offs: &[u64] = cast(self.s(Sec::EntColdOff));
        let cold_data = self.s(Sec::EntCold);
        let Some(&cbase_u64) = cold_offs.get(blk) else { return NONE };
        let Some(mut p) = usize::try_from(cbase_u64).ok().and_then(|cbase| cbase.checked_add(cold_rel)) else { return NONE };
        if p >= cold_data.len() {
            return NONE;
        }
        get(cold_data, &mut p) as u32
    }
    /// Decodes entry `id` reusing `cursor` across ascending `id`s (e.g. inside one grid cell). In a v4 shard
    /// only the hot fields (kind, class, place, point, importance, rank, word counts, and whether it has house
    /// numbers or a postcode): `street_ext` decodes a street's extent on demand and `ent_cold` reads the others
    /// (`nums` does so itself).
    #[inline]
    pub fn ent_cursor(&self, id: u32, cursor: &mut (usize, usize, usize)) -> Ent<'_> {
        if let Some(h) = self.hot_view() {
            return h.ent_hot(id, None).0;
        }
        self.ent_raw(id, None, cursor).0
    }
    /// Decodes entry `id` and its tokens in one pass, advancing `cursor` (`(block, entry_in_block, byte_off)`)
    /// when called on ascending `id`s so consecutive entries of one `ENT_BLOCK` are walked once. In a v4 shard
    /// only the hot fields, as `ent_cursor`.
    pub fn ent_tokens(&self, id: u32, toks: &mut [u32; 96], cursor: &mut (usize, usize, usize)) -> (Ent<'_>, usize) {
        if let Some(h) = self.hot_view() {
            return h.ent_hot(id, Some(toks));
        }
        self.ent_raw(id, Some(toks), cursor)
    }
    /// Fills the fields of the cold record (names, postcode, OSM id, the extent of what is not a street, address,
    /// house numbers) into an entry that has only its hot row. Nothing to do in a v3 shard, or a second time.
    #[inline]
    pub fn ent_cold(&self, e: &mut Ent<'_>) {
        if e.cold || !self.v4 {
            return;
        }
        e.cold = true;
        if e.id >= self.n_ents {
            return;
        }
        let offs: &[u64] = cast(self.s(Sec::EntColdOff));
        let b = self.s(Sec::EntCold);
        let Some(&cbase_u64) = offs.get(e.id as usize / HOT_BLOCK) else { return };
        let Some(cbase) = usize::try_from(cbase_u64).ok().filter(|&c| c < b.len()) else { return };
        let Some(mut p) = cbase.checked_add(e.cold_rel as usize).filter(|&p| p < b.len()) else { return };
        let flags = e.flags;
        e.name = get(b, &mut p) as u32;
        if e.has_pc {
            e.postcode = get(b, &mut p) as u32;
        }
        if flags & F_OSM != 0 {
            let v = get(b, &mut p);
            e.osm_id = v >> 2;
            e.osm_type = match v & 3 {
                1 => b'N',
                2 => b'W',
                3 => b'R',
                _ => {
                    // (past the section's end in a damaged file: `get` reads zeros there, and so does this)
                    p += 1;
                    b.get(p - 1).copied().unwrap_or(0)
                }
            };
        }
        if flags & F_EXT != 0 && e.kind != 1 {
            e.ext = Some(get_ext(b, &mut p, e.x, e.y));
        }
        if flags & F_EN != 0 {
            e.name_en = get(b, &mut p) as u32;
        }
        if flags & F_ADDR != 0 {
            e.street = (get(b, &mut p) as u32).wrapping_sub(1);
            e.hnr = (get(b, &mut p) as u32).wrapping_sub(1);
        }
        if flags & F_NUM != 0 {
            // (a block with house numbers begins with where its first street's numbers and OSM ids are; its
            // streets count from there)
            let mut h = cbase;
            let num_base = get(b, &mut h);
            let osm_base = get(b, &mut h);
            e.num_off = num_base.wrapping_add(get(b, &mut p));
            e.nnum = get(b, &mut p) as u32;
            e.num_osm_off = match get(b, &mut p) {
                0 => NONE_OFF,
                v => osm_base.wrapping_add(v - 1),
            };
        }
    }
    /// Two-stage software prefetch for ascending candidate scoring: warms `EntBlocks` for `far_id` and
    /// `EntData` for `near_id` into L1 so random accesses across large shards overlap DRAM latency.
    #[inline(always)]
    pub fn prefetch_ent(&self, near_id: u32, far_id: u32) {
        if let Some(h) = self.hot_view() {
            h.prefetch(near_id, far_id);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let blocks: &[u64] = cast(self.s(Sec::EntBlocks));
            let data = self.s(Sec::EntData);
            let fblk = far_id as usize / ENT_BLOCK;
            if fblk < blocks.len() {
                // SAFETY: `fblk < blocks.len()`, and `_mm_prefetch` is a non-faulting hint.
                unsafe { _mm_prefetch(blocks.as_ptr().add(fblk) as *const i8, _MM_HINT_T0) };
            }
            let nblk = near_id as usize / ENT_BLOCK;
            if nblk < blocks.len() {
                let off = blocks[nblk] as usize;
                if off < data.len() {
                    // SAFETY: `off < data.len()`, and `_mm_prefetch` is a non-faulting hint.
                    unsafe { _mm_prefetch(data.as_ptr().add(off) as *const i8, _MM_HINT_T0) };
                    if off + 64 < data.len() {
                        // SAFETY: `off + 64 < data.len()`, and `_mm_prefetch` is a non-faulting hint.
                        unsafe { _mm_prefetch(data.as_ptr().add(off + 64) as *const i8, _MM_HINT_T0) };
                    }
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (near_id, far_id);
        }
    }
    #[inline]
    fn ent_raw(&self, id: u32, out_toks: Option<&mut [u32; 96]>, cursor: &mut (usize, usize, usize)) -> (Ent<'_>, usize) {
        let empty = || {
            (
                Ent {
                    name: NONE,
                    adm: NONE,
                    postcode: NONE,
                    name_en: NONE,
                    street: NONE,
                    hnr: NONE,
                    cold: true,
                    id,
                    num_osm_off: NONE_OFF,
                    ..Default::default()
                },
                0,
            )
        };
        if id >= self.n_ents {
            return empty();
        }
        let blocks: &[u64] = cast(self.s(Sec::EntBlocks));
        let data = self.s(Sec::EntData);
        let blk = id as usize / ENT_BLOCK;
        let idx = id as usize % ENT_BLOCK;
        let Some(&blk_off) = blocks.get(blk) else { return empty() };
        let Ok(blk_base) = usize::try_from(blk_off) else { return empty() };
        let (mut cur_idx, mut p) = if cursor.0 == blk && cursor.1 <= idx { (cursor.1, cursor.2) } else { (0, blk_base) };
        while cur_idx < idx {
            if p >= data.len() {
                return empty();
            }
            let n = get(data, &mut p) as usize;
            let Some(next) = p.checked_add(n).filter(|&end| end <= data.len()) else { return empty() };
            p = next;
            cur_idx += 1;
        }
        if p >= data.len() {
            return empty();
        }
        let n = get(data, &mut p) as usize;
        let Some(next_p) = p.checked_add(n).filter(|&end| end <= data.len()) else { return empty() };
        *cursor = (blk, idx + 1, next_p);
        // read in the section, bounded by `next_p` so a malformed v3 record never panics
        let b = &data[..next_p];
        let Some(&flags) = b.get(p) else { return empty() };
        p += 1;
        let mut e =
            Ent { kind: flags & 3, joined: flags & F_JOINED != 0, flags, cold: true, id, num_osm_off: NONE_OFF, ..Default::default() };
        e.class = get(b, &mut p) as u32;
        e.name = get(b, &mut p) as u32;
        e.adm = (get(b, &mut p) as u32).wrapping_sub(1);
        e.postcode = (get(b, &mut p) as u32).wrapping_sub(1);
        e.has_pc = e.postcode != NONE;
        e.x = (get(b, &mut p) as i32).wrapping_add(self.meta.origin[0]);
        e.y = (get(b, &mut p) as i32).wrapping_add(self.meta.origin[1]);
        let Some(ir) = b.get(p..p + 2) else { return empty() };
        e.imp = ir[0];
        e.rank = ir[1];
        p += 2;
        if flags & F_OSM != 0 {
            let Some(&ot) = b.get(p) else { return empty() };
            e.osm_type = ot;
            p += 1;
            e.osm_id = get(b, &mut p);
        }
        if flags & F_EXT != 0 {
            let w = e.x.wrapping_sub(get(b, &mut p) as i32);
            let n = e.y.wrapping_add(get(b, &mut p) as i32);
            let ea = e.x.wrapping_add(get(b, &mut p) as i32);
            let s = e.y.wrapping_sub(get(b, &mut p) as i32);
            e.ext = Some([w, n, ea, s]);
        }
        e.name_en = if flags & F_EN != 0 { get(b, &mut p) as u32 } else { NONE };
        if flags & F_ADDR != 0 {
            e.street = (get(b, &mut p) as u32).wrapping_sub(1);
            e.hnr = (get(b, &mut p) as u32).wrapping_sub(1);
        } else {
            e.street = NONE;
            e.hnr = NONE;
        }
        let Some(cnts) = b.get(p..p + 4) else { return empty() };
        e.nw = cnts[0];
        e.nn = cnts[1];
        e.nx = cnts[2];
        e.nc = cnts[3];
        p += 4;
        let start = p;
        let total = e.nn as usize + e.nx as usize + e.nc as usize;
        let mut ntok = 0usize;
        if let Some(out) = out_toks {
            for k in 0..total {
                if p >= b.len() {
                    break;
                }
                let t = get(b, &mut p) as u32;
                if let Some(slot) = out.get_mut(k) {
                    *slot = t;
                    ntok = k + 1;
                }
            }
        } else {
            for _ in 0..total {
                if p >= b.len() {
                    break;
                }
                get(b, &mut p);
            }
        }
        e.toks = &b[start..p];
        if flags & F_NUM != 0 && p < b.len() {
            e.num_off = get(b, &mut p);
            e.nnum = get(b, &mut p) as u32;
        }
        (e, ntok)
    }
    pub fn adm(&self, id: u32) -> Adm<'_> {
        let off: &[u32] = cast(self.s(Sec::AdmOff));
        let i = id as usize;
        let b = match (off.get(i), off.get(i + 1)) {
            (Some(&a), Some(&b_end)) => self.s(Sec::AdmData).get(a as usize..b_end as usize).unwrap_or(&[]),
            _ => &[],
        };
        if b.is_empty() {
            return Adm { city: NONE, district: NONE, county: NONE, state: NONE, cc: NONE, locality: NONE, near: &[], far: &[] };
        }
        let mut p = 0;
        let mut f = || (get(b, &mut p) as u32).wrapping_sub(1);
        let (city, district, county, state, cc, locality) = (f(), f(), f(), f(), f(), f());
        let n = get(b, &mut p) as usize;
        let split = p.saturating_add(n).min(b.len());
        Adm { city, district, county, state, cc, locality, near: &b[p..split], far: &b[split..] }
    }
    pub fn n_classes(&self) -> usize {
        cast::<u32>(self.s(Sec::ClsOff)).len().saturating_sub(1)
    }
    /// `category::tier` of a class.
    pub fn class_tier(&self, id: u32) -> i8 {
        let tiers = self.class_tiers.get_or_init(|| {
            let strs = self.strs();
            let (mut k, mut v) = (String::new(), String::new());
            (0..self.n_classes() as u32)
                .map(|c| {
                    let class = self.class(c);
                    crate::category::tier(strs.get(class.key, &mut k), strs.get(class.value, &mut v))
                })
                .collect()
        });
        tiers.get(id as usize).copied().unwrap_or(0)
    }
    pub fn class(&self, id: u32) -> Class<'_> {
        let off: &[u32] = cast(self.s(Sec::ClsOff));
        let i = id as usize;
        let b = match (off.get(i), off.get(i + 1)) {
            (Some(&a), Some(&b_end)) => self.s(Sec::ClsData).get(a as usize..b_end as usize).unwrap_or(&[]),
            _ => &[],
        };
        if b.is_empty() {
            return Class { key: NONE, value: NONE, words: &[] };
        }
        let mut p = 0;
        let key = get(b, &mut p) as u32;
        let value = get(b, &mut p) as u32;
        Class { key, value, words: &b[p..] }
    }
    /// The house numbers of a street, in the order of their leading number.
    pub fn nums(&self, e: &Ent, mut each: impl FnMut(u32, Num) -> bool) {
        if e.nnum == 0 {
            return;
        }
        // (an entry with only its hot row: where its numbers are is in the cold record)
        let mut full = *e;
        self.ent_cold(&mut full);
        let e = &full;
        // (a cold record of a damaged file may point outside the section: such a street has no numbers)
        let Some(b) = usize::try_from(e.num_off).ok().and_then(|at| self.s(Sec::NumData).get(at..)) else { return };
        let mut p = 0;
        let (mut n, mut x, mut y) = (0u32, e.x, e.y);
        for i in 0..e.nnum {
            if p >= b.len() {
                return;
            }
            let v = get(b, &mut p);
            let mut rest = "";
            if v & 1 != 0 {
                let Some(&len) = b.get(p) else { return };
                let len = len as usize;
                let Some(slice) = b.get(p + 1..p + 1 + len) else { return };
                rest = std::str::from_utf8(slice).unwrap_or("");
                p += 1 + len;
            }
            let num = if v & 2 != 0 {
                u32::MAX
            } else {
                n = n.wrapping_add((v >> 2) as u32);
                n
            };
            x = x.wrapping_add(get_signed(b, &mut p) as i32);
            y = y.wrapping_add(get_signed(b, &mut p) as i32);
            if !each(i, Num { n: num, rest, x, y }) {
                return;
            }
        }
    }
    /// Walks a street's house number coordinates `(index, x, y)` without decoding number strings or UTF-8 suffixes.
    /// Used on the reverse geocoding hot path where only spatial distance is needed.
    #[inline]
    pub fn num_coords(&self, e: &Ent, mut each: impl FnMut(u32, i32, i32)) {
        if e.nnum == 0 {
            return;
        }
        let mut full = *e;
        self.ent_cold(&mut full);
        let e = &full;
        let Some(b) = usize::try_from(e.num_off).ok().and_then(|at| self.s(Sec::NumData).get(at..)) else { return };
        let mut p = 0;
        let (mut x, mut y) = (e.x, e.y);
        for i in 0..e.nnum {
            if p >= b.len() {
                return;
            }
            let v = get(b, &mut p);
            if v & 1 != 0 {
                let Some(&len) = b.get(p) else { return };
                let next = p + 1 + len as usize;
                if next > b.len() {
                    return;
                }
                p = next;
            }
            x = x.wrapping_add(get_signed(b, &mut p) as i32);
            y = y.wrapping_add(get_signed(b, &mut p) as i32);
            each(i, x, y);
        }
    }
    pub fn num(&self, e: &Ent, i: u32) -> Option<(String, i32, i32)> {
        let mut out = None;
        self.nums(e, |k, n| {
            if k == i {
                out = Some((n.text(), n.x, n.y));
                return false;
            }
            true
        });
        out
    }
    /// OpenStreetMap `(osm_type, osm_id)` of a street's `num_idx`-th house number, if stored.
    /// Returns `None` on older shards without `NumOsmData` or for register-only house numbers.
    pub fn num_osm(&self, id: u32, num_idx: u32) -> Option<(u8, u64)> {
        if let Some(h) = self.hot_view() {
            if id >= self.n_ents {
                return None;
            }
            return self.num_osm_ent(&h.ent_hot(id, None).0, num_idx);
        }
        let idx: &[u64] = cast(self.s(Sec::NumOsmOff));
        if idx.is_empty() {
            return None;
        }
        let pos = idx.partition_point(|&v| (v >> 32) < id as u64);
        let &entry = idx.get(pos)?;
        if (entry >> 32) as u32 != id {
            return None;
        }
        self.num_osm_at(entry & 0xffff_ffff, num_idx)
    }
    /// As `num_osm`, of an entry already read. In a v4 shard its cold record says where the street's OSM ids
    /// are (it is read here if the entry has only its hot row), so nothing is searched; a v3 shard looks the
    /// entry up in `NumOsmOff`.
    pub fn num_osm_ent(&self, e: &Ent, num_idx: u32) -> Option<(u8, u64)> {
        if !self.v4 {
            return self.num_osm(e.id, num_idx);
        }
        if e.nnum == 0 {
            return None;
        }
        let mut full = *e;
        self.ent_cold(&mut full);
        if full.num_osm_off == NONE_OFF || num_idx >= full.nnum {
            return None;
        }
        self.num_osm_at(full.num_osm_off, num_idx)
    }
    /// The `num_idx`-th of the house OSM ids that begin at `off` in `NumOsmData`.
    fn num_osm_at(&self, off: u64, num_idx: u32) -> Option<(u8, u64)> {
        let data = self.s(Sec::NumOsmData);
        // (an offset of a damaged file may point outside the section)
        let mut p = usize::try_from(off).ok().filter(|&p| p < data.len())?;
        let mut prev = [0i64; 4];
        for k in 0..=num_idx {
            if p >= data.len() {
                return None;
            }
            let v = get(data, &mut p);
            if v == 0 {
                if k == num_idx {
                    return None;
                }
                continue;
            }
            let t = (v & 3) as usize;
            let zz = v >> 2;
            let delta = ((zz >> 1) as i64) ^ -((zz & 1) as i64);
            let oid = prev[t].wrapping_add(delta);
            prev[t] = oid;
            if k == num_idx {
                let ch = match t {
                    1 => b'N',
                    2 => b'W',
                    3 => b'R',
                    _ => return None,
                };
                return (oid > 0).then_some((ch, oid as u64));
            }
        }
        None
    }
    /// Coordinate scale in integer units per degree (`100_000` on legacy shards, `10_000_000` on new shards).
    #[inline(always)]
    pub fn coord_scale(&self) -> u32 {
        if self.meta.coord_scale == 0 {
            100_000
        } else {
            self.meta.coord_scale
        }
    }
    /// Coordinate scale as `f64` units per degree.
    #[inline(always)]
    pub fn unit(&self) -> f64 {
        self.coord_scale() as f64
    }
    /// Spatial grid cell width in this shard's coordinate units (`0.01°`: `1_000` at 1e5, `100_000` at 1e7).
    #[inline(always)]
    pub fn cell_units(&self) -> i32 {
        (self.coord_scale() / 100) as i32
    }
    /// Hoisted view over this shard's spatial grid for ring and box scans without repeated section lookups.
    #[inline]
    pub fn grid_view(&self) -> GridView<'_> {
        let cell = self.cell_units();
        GridView {
            keys: cast(self.s(Sec::GridKeys)),
            off: cast(self.s(Sec::GridOff)),
            data: self.s(Sec::GridData),
            ox: self.meta.origin[0].div_euclid(cell),
            oy: self.meta.origin[1].div_euclid(cell),
        }
    }
    /// The entries in the grid cell around a point (in units), most important first.
    pub fn cell(&self, cx: i32, cy: i32, each: impl FnMut(u32)) {
        self.grid_view().cell(cx, cy, each);
    }
    /// The dictionary words with this phonetic code.
    pub fn phon(&self, hash: u32, mut each: impl FnMut(u32)) {
        let v: &[u64] = cast(self.s(Sec::Phon));
        let lo = v.partition_point(|x| ((x >> 32) as u32) < hash);
        for x in &v[lo..] {
            if (x >> 32) as u32 != hash {
                break;
            }
            let id = *x as u32;
            if id < self.n_words {
                each(id);
            }
        }
    }
    /// The most important entries of the words that begin with `p`, when `p` is common enough to have them.
    pub fn prefix_top(&self, p: &str) -> Option<&[u32]> {
        if p.len() > PFX_KEY {
            return None;
        }
        let keys = self.s(Sec::PfxKeys);
        let mut key = [0u8; PFX_KEY];
        key[..p.len()].copy_from_slice(p.as_bytes());
        let n = keys.len() / PFX_KEY;
        let (mut lo, mut hi) = (0, n);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if keys[mid * PFX_KEY..(mid + 1) * PFX_KEY] < key[..] {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < n && keys[lo * PFX_KEY..(lo + 1) * PFX_KEY] == key[..] {
            let ids: &[u32] = cast(self.s(Sec::PfxIds));
            let s = ids.get(lo * PFX_TOP..(lo + 1) * PFX_TOP)?;
            let n = s.iter().position(|&x| x == NONE).unwrap_or(PFX_TOP);
            return Some(&s[..n]);
        }
        None
    }
    /// The one-degree cells the shard has anything in: bit `y * 360 + x` for the cell west of `x - 179`
    /// degrees east and south of `y - 89` degrees north.
    pub fn cover(&self) -> &[u8] {
        self.s(Sec::Cover)
    }
    /// Hoisted view over this shard's street polylines so reverse geocoding avoids repeated section lookups.
    #[inline]
    pub fn geom_view(&self) -> GeomView<'_> {
        GeomView { idx: cast(self.s(Sec::GeomOff)), data: self.s(Sec::GeomData), v4: self.v4 }
    }
    /// Simplified polylines of a street (each polyline as `(x, y)` in units of 1e-5 degrees).
    /// Returns true if the street had stored geometry.
    pub fn geom(&self, id: u32, ex: i32, ey: i32, pts: &mut Vec<(i32, i32)>, each: impl FnMut(&[(i32, i32)])) -> bool {
        self.geom_view().geom(id, ex, ey, pts, each)
    }
    /// Translated display name string id for `lang` (`de`, `fr`, `it`, or any code in `Meta.name_langs`), if stored.
    pub fn lang_name(&self, id: u32, lang: &str) -> Option<u32> {
        let code: u64 = match lang {
            "de" => 1,
            "fr" => 2,
            "it" => 3,
            other => {
                if other.is_empty() {
                    return None;
                }
                self.meta.name_langs.iter().take(11).position(|l| l.eq_ignore_ascii_case(other)).map(|i| 4 + i as u64)?
            }
        };
        let v: &[u64] = cast(self.s(Sec::LangNames));
        let key = (id as u64) << 32 | (code << 28);
        let pos = v.partition_point(|&x| x < key);
        let &entry = v.get(pos)?;
        if (entry >> 28) == (id as u64) << 4 | code {
            Some((entry & 0x0FFF_FFFF) as u32)
        } else {
            None
        }
    }
    /// Visits every translated/promoted name `(code, str_id)` stored in `Sec::LangNames` for entry `id` with a single
    /// binary search. Return `false` from `f` to stop early.
    #[inline]
    pub fn for_each_lang_name(&self, id: u32, mut f: impl FnMut(u8, u32) -> bool) {
        let v: &[u64] = cast(self.s(Sec::LangNames));
        if v.is_empty() {
            return;
        }
        let start = (id as u64) << 32;
        let mut pos = v.partition_point(|&x| x < start);
        while let Some(&entry) = v.get(pos) {
            if (entry >> 32) != id as u64 {
                break;
            }
            let code = ((entry >> 28) & 0xF) as u8;
            let sid = (entry & 0x0FFF_FFFF) as u32;
            if !f(code, sid) {
                break;
            }
            pos += 1;
        }
    }
    /// Language label for a `Sec::LangNames` 4-bit code (`1..=15`), used by `&debug=1`.
    pub fn lang_label(&self, code: u8) -> Option<&str> {
        match code {
            1 => Some("de"),
            2 => Some("fr"),
            3 => Some("it"),
            4..=14 => self.meta.name_langs.get((code - 4) as usize).map(String::as_str),
            15 => Some("extra"),
            _ => None,
        }
    }
    /// Translated administrative field string id for `adm` tuple, `field` (`0=city, 1=district, 2=county,
    /// 3=state, 4=locality`) and `lang` (`en`, `de`, `fr`, `it`), if stored.
    pub fn adm_lang(&self, adm: u32, field: u8, lang: &str) -> Option<u32> {
        let code: u64 = match lang {
            "en" => 0,
            "de" => 1,
            "fr" => 2,
            "it" => 3,
            _ => return None,
        };
        let v: &[u64] = cast(self.s(Sec::AdmLangNames));
        if v.is_empty() {
            return None;
        }
        let tag = ((adm as u64) << 8) | ((field as u64) << 4) | code;
        let key = tag << 28;
        let pos = v.partition_point(|&x| x < key);
        let &entry = v.get(pos)?;
        if (entry >> 28) == tag {
            Some((entry & 0x0FFF_FFFF) as u32)
        } else {
            None
        }
    }
    /// Fast membership filter for `World::guess()` so shards that do not know a query word never fault in their
    /// dictionary pages. False positives are possible (~1 %); false negatives never occur.
    #[inline]
    pub fn may_have_word(&self, w: &str) -> bool {
        self.bloom_has(0, w.as_bytes())
    }
    /// Fast membership filter for a prefix word in `World::guess()`: checks the 3-character prefix when `w` has
    /// at least 3 characters.
    #[inline]
    pub fn may_have_prefix(&self, w: &str) -> bool {
        match prefix3(w) {
            Some(p3) => self.bloom_has(1, p3.as_bytes()),
            None => true,
        }
    }
    #[inline]
    fn bloom_has(&self, tag: u8, bytes: &[u8]) -> bool {
        let b = self.s(Sec::WordBloom);
        if b.is_empty() {
            return true;
        }
        let bits = (b.len() as u64) * 8;
        let (h1, h2) = bloom_hashes(tag, bytes);
        let b1 = ((h1 as u128 * bits as u128) >> 64) as usize;
        let b2 = ((h2 as u128 * bits as u128) >> 64) as usize;
        (b[b1 >> 3] & (1 << (b1 & 7))) != 0 && (b[b2 >> 3] & (1 << (b2 & 7))) != 0
    }
    /// Whether the shard has anything in the one-degree cell around a point (wraps longitude across ±180°
    /// and clamps exact +180° / +90° boundary coordinates).
    pub fn covers(&self, lon: f64, lat: f64) -> bool {
        if !lon.is_finite() || !lat.is_finite() || !(-90.0..=90.0).contains(&lat) {
            return false;
        }
        let c = self.s(Sec::Cover);
        if c.len() < 360 * 180 / 8 {
            return false;
        }
        let y = ((lat + 90.0).floor() as i32).clamp(0, 179);
        let x = if lon == 180.0 { 359 } else { ((lon + 180.0).floor() as i32).rem_euclid(360) };
        let bit = (y * 360 + x) as usize;
        c[bit / 8] & (1 << (bit % 8)) != 0
    }
}

/// Hoisted view over a v4 shard's hot rows, avoiding per-candidate section lookups and width shifts.
#[derive(Clone, Copy)]
pub struct HotView<'a> {
    offs: &'a [u64],
    data: &'a [u8],
    n_ents: usize,
    origin: [i32; 2],
    l: Layout,
}
impl<'a> HotView<'a> {
    /// A v4 entry's hot row and its words: found by position, every field one load, shift and mask.
    #[inline(always)]
    pub fn ent_hot(&self, id: u32, out_toks: Option<&mut [u32; 96]>) -> (Ent<'a>, usize) {
        let empty = || {
            (
                Ent {
                    name: NONE,
                    adm: NONE,
                    postcode: NONE,
                    name_en: NONE,
                    street: NONE,
                    hnr: NONE,
                    cold: true,
                    id,
                    num_osm_off: NONE_OFF,
                    ..Default::default()
                },
                0,
            )
        };
        if id as usize >= self.n_ents {
            return empty();
        }
        let (blk, idx) = (id as usize / HOT_BLOCK, id as usize % HOT_BLOCK);
        let rows = self.n_ents.saturating_sub(blk * HOT_BLOCK).min(HOT_BLOCK);
        let l = &self.l;
        let Some(&base_u64) = self.offs.get(blk) else { return empty() };
        let Ok(base) = usize::try_from(base_u64) else { return empty() };
        if !base.checked_add(l.rows_len(rows)).and_then(|end| end.checked_add(8)).is_some_and(|end| end <= self.data.len()) {
            return empty();
        }
        let blk_data = &self.data[base..];
        let row = idx * l.row;
        // (flags, importance, rank and the four counts are the first 56 bits at most: one load)
        let head = load(blk_data, row);
        let h = |k: usize| (head >> l.at[k]) as u32 & l.mask[k];
        let f = |k: usize| load(blk_data, row + l.at[k] as usize) as u32 & l.mask[k];
        let flags = head as u8;
        let rank_byte = (head >> 16) as u8;
        let word_rel = f(hf::WORD_AT) as usize;
        let mut e = Ent {
            kind: flags & 3,
            joined: flags & F_JOINED != 0,
            imp: (head >> 8) as u8,
            rank: rank_byte & !R_POSTCODE,
            has_pc: rank_byte & R_POSTCODE != 0,
            nw: h(hf::NW) as u8,
            nn: h(hf::NN) as u8,
            nx: h(hf::NX) as u8,
            nc: h(hf::NC) as u8,
            class: f(hf::CLASS),
            adm: f(hf::ADM).wrapping_sub(1),
            x: (f(hf::X) as i32).wrapping_add(self.origin[0]),
            y: (f(hf::Y) as i32).wrapping_add(self.origin[1]),
            name_en: NONE,
            postcode: NONE,
            street: NONE,
            hnr: NONE,
            nnum: u32::from(flags & F_NUM != 0),
            tw: l.word as u8,
            flags,
            cold_rel: f(hf::COLD_AT),
            ext_off: 0,
            id,
            num_osm_off: NONE_OFF,
            ..Default::default()
        };
        let mut total = e.nn as usize + e.nx as usize + e.nc as usize;
        let len = l.words_len(total);
        // (the row's word offset is not checked when a shard is opened: in a damaged file it may point outside
        // the section, and such an entry has no words)
        let toks = base
            .checked_add(l.rows_len(rows))
            .and_then(|s| s.checked_add(word_rel))
            .and_then(|start| start.checked_add(len + 8).and_then(|end| self.data.get(start..end)).map(|t| (start, t)));
        e.toks = match toks {
            Some((start, t)) => {
                if flags & F_EXT != 0 && e.kind == 1 {
                    e.ext_off = start + len;
                }
                t
            }
            None => {
                (e.nw, e.nn, e.nx, e.nc, total) = (0, 0, 0, 0, 0);
                &[]
            }
        };
        let mut ntok = 0;
        if let Some(out) = out_toks {
            ntok = total.min(96);
            copy_tokens(e.toks, l.word, &mut out[..ntok]);
        }
        (e, ntok)
    }
    /// Lazily decodes a street's extent from `EntHot` only when distance scoring or formatting needs it.
    #[inline(always)]
    pub fn street_ext(&self, e: &Ent<'_>) -> Option<[i32; 4]> {
        if let Some(ext) = e.ext {
            return Some(ext);
        }
        if e.ext_off != 0 {
            let mut p = e.ext_off;
            return Some(get_ext(self.data, &mut p, e.x, e.y));
        }
        None
    }
    /// Two-stage software prefetch for ascending candidate scoring on v4 hot rows.
    #[inline(always)]
    pub fn prefetch(&self, near_id: u32, far_id: u32) {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let fblk = far_id as usize / HOT_BLOCK;
            if fblk < self.offs.len() {
                // SAFETY: `fblk < self.offs.len()`, and `_mm_prefetch` is a non-faulting hint.
                unsafe { _mm_prefetch(self.offs.as_ptr().add(fblk) as *const i8, _MM_HINT_T0) };
            }
            let (nblk, idx) = (near_id as usize / HOT_BLOCK, near_id as usize % HOT_BLOCK);
            if (near_id as usize) < self.n_ents && nblk < self.offs.len() {
                if let Ok(base) = usize::try_from(self.offs[nblk]) {
                    let rows = self.n_ents.saturating_sub(nblk * HOT_BLOCK).min(HOT_BLOCK);
                    let at = base.saturating_add((idx * self.l.row) >> 3);
                    let words = base.saturating_add(self.l.rows_len(rows));
                    if at < self.data.len() {
                        // SAFETY: `at < self.data.len()`, and `_mm_prefetch` is a non-faulting hint.
                        unsafe { _mm_prefetch(self.data.as_ptr().add(at) as *const i8, _MM_HINT_T0) };
                    }
                    if words < self.data.len() {
                        // SAFETY: `words < self.data.len()`, and `_mm_prefetch` is a non-faulting hint.
                        unsafe { _mm_prefetch(self.data.as_ptr().add(words) as *const i8, _MM_HINT_T0) };
                    }
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (near_id, far_id);
        }
    }
}

pub struct Postings<'a> {
    b: &'a [u8],
    pos: usize,
    pub left: u32,
    last: u32,
}
impl Iterator for Postings<'_> {
    type Item = u32;
    #[inline]
    fn next(&mut self) -> Option<u32> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        self.last = self.last.wrapping_add(get(self.b, &mut self.pos) as u32);
        Some(self.last)
    }
}

/// Hoisted view over a shard's spatial grid (`GridKeys`, `GridOff`, `GridData`).
#[derive(Clone, Copy)]
pub struct GridView<'a> {
    keys: &'a [u32],
    off: &'a [u32],
    data: &'a [u8],
    ox: i32,
    oy: i32,
}
impl<'a> GridView<'a> {
    #[inline]
    fn walk_bucket(&self, i: usize, each: &mut impl FnMut(u32)) {
        let (Some(&a), Some(&b_end)) = (self.off.get(i), self.off.get(i + 1)) else { return };
        let Some(b) = self.data.get(a as usize..b_end as usize) else { return };
        let (mut p, mut id) = (0, 0u32);
        while p < b.len() {
            id = id.wrapping_add(get(b, &mut p) as u32);
            each(id);
        }
    }
    /// Entries in one grid cell `(cx, cy)`.
    #[inline]
    pub fn cell(&self, cx: i32, cy: i32, mut each: impl FnMut(u32)) {
        let (cx, cy) = (cx - self.ox, cy - self.oy);
        if !(0..65536).contains(&cx) || !(0..65536).contains(&cy) {
            return;
        }
        let key = (cx as u32) << 16 | cy as u32;
        let Ok(i) = self.keys.binary_search(&key) else { return };
        self.walk_bucket(i, &mut each);
    }
    /// Entries in all non-empty grid cells of column `cx` with `cy` in `[cy0, cy1]`, using one binary search
    /// instead of one per cell because `GridKeys` is sorted by `(cx << 16) | cy`.
    #[inline]
    pub fn col_range(&self, cx: i32, cy0: i32, cy1: i32, mut each: impl FnMut(u32)) {
        let cx = cx - self.ox;
        if !(0..65536).contains(&cx) {
            return;
        }
        let y0 = (cy0 - self.oy).max(0);
        let y1 = (cy1 - self.oy).min(65535);
        if y0 > y1 {
            return;
        }
        let lo_key = (cx as u32) << 16 | y0 as u32;
        let hi_key = (cx as u32) << 16 | y1 as u32;
        let mut i = self.keys.partition_point(|&k| k < lo_key);
        while i < self.keys.len() && self.keys[i] <= hi_key {
            self.walk_bucket(i, &mut each);
            i += 1;
        }
    }
}

/// Hoisted view over a shard's street polylines (`GeomOff`, `GeomData`).
#[derive(Clone, Copy)]
pub struct GeomView<'a> {
    idx: &'a [u64],
    data: &'a [u8],
    v4: bool,
}
impl<'a> GeomView<'a> {
    #[inline]
    fn geom_at(&self, id: u32) -> Option<usize> {
        let idx = self.idx;
        if idx.is_empty() {
            return None;
        }
        if !self.v4 {
            let &entry = idx.get(idx.partition_point(|&v| (v >> 32) < id as u64))?;
            return ((entry >> 32) as u32 == id).then_some((entry as u32) as usize);
        }
        let data = self.data;
        let &entry = idx.get(idx.partition_point(|&v| (v >> 32) <= id as u64).checked_sub(1)?)?;
        let mut p = (entry as u32) as usize;
        let head = get(data, &mut p) as usize;
        let end = p.checked_add(head).filter(|&end| end <= data.len())?;
        let (mut cur, mut at) = (entry >> 32, end);
        for _ in 1..GEOM_BLOCK {
            if cur >= id as u64 || p >= end {
                break;
            }
            cur = cur.wrapping_add(get(data, &mut p));
            at = at.checked_add(get(data, &mut p) as usize)?;
        }
        (cur == id as u64).then_some(at)
    }
    /// Simplified polylines of a street (each polyline as `(x, y)` in units of 1e-5 degrees).
    #[inline]
    pub fn geom(&self, id: u32, ex: i32, ey: i32, pts: &mut Vec<(i32, i32)>, mut each: impl FnMut(&[(i32, i32)])) -> bool {
        let data = self.data;
        let Some(mut p) = self.geom_at(id).filter(|&p| p < data.len()) else { return false };
        let n_lines = get(data, &mut p) as usize;
        for _ in 0..n_lines.min(64) {
            let n_pts = get(data, &mut p) as usize;
            pts.clear();
            let (mut x, mut y) = (ex, ey);
            for _ in 0..n_pts.min(256) {
                if p >= data.len() {
                    break;
                }
                x = x.wrapping_add(get_signed(data, &mut p) as i32);
                y = y.wrapping_add(get_signed(data, &mut p) as i32);
                pts.push((x, y));
            }
            if pts.len() >= 2 {
                each(pts);
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `get` and `get_slow` return the same value and position.
    fn same(b: &[u8], at: usize) {
        let (mut p, mut q) = (at, at);
        let (v, w) = (get(b, &mut p), get_slow(b, &mut q));
        assert_eq!((v, p), (w, q), "at {at} of {b:?}");
    }

    #[test]
    fn a_hot_field_gets_the_bytes_its_largest_value_needs() {
        for (max, w) in [(0, 1), (255, 1), (256, 2), (65_535, 2), (65_536, 3), (16_777_215, 3), (16_777_216, 4), (u32::MAX as u64, 4)] {
            assert_eq!(Hot::width(max), w, "{max}");
        }
        let b = [0x11, 0x22, 0x33, 0x44, 0x55];
        assert_eq!([rd(&b, 0, 1), rd(&b, 0, 2), rd(&b, 1, 3), rd(&b, 1, 4)], [0x11, 0x2211, 0x44_3322, 0x5544_3322]);
        let h = Hot { class: 2, adm: 2, x: 3, y: 3, word: 3, ..Default::default() };
        assert_eq!(h.row(), 21);
        // revision 1 as bits: every field where its bytes were
        let l = Layout::of(&h, 1).unwrap();
        assert_eq!((l.row, l.word), (8 * 21, 24));
        assert_eq!(l.at.map(|a| a / 8), [0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 14, 17, 19]);
        assert!(Layout::of(&Hot { class: 5, ..h }, 1).is_err());
        assert!(Layout::of(&h, 3).is_err());
        for (max, b) in [(0, 0), (1, 1), (2, 2), (255, 8), (256, 9), (u32::MAX as u64, 32)] {
            assert_eq!(Hot::bits(max), b, "{max}");
        }
    }

    #[test]
    fn bit_packed_rows_and_words_read_back() {
        let h = Hot { class: 11, adm: 16, x: 20, y: 19, word: 19, counts: [3, 5, 4, 2], word_at: 9, cold_at: 10 };
        let l = Layout::of(&h, 2).unwrap();
        assert_eq!(l.row, 24 + 14 + 11 + 16 + 20 + 19 + 19);
        assert!(Layout::of(&Hot { counts: [9, 0, 0, 0], ..h }, 2).is_err());
        assert!(Layout::of(&Hot { word: 0, ..h }, 2).is_err());
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        // rows of random fields, each at its full width somewhere, read back in place
        let rows: Vec<[u32; hf::N]> =
            (0..37).map(|r| std::array::from_fn(|k| if r == k { mask(l.width[k]) } else { next() as u32 & mask(l.width[k]) })).collect();
        let mut w = BitWriter::default();
        for r in &rows {
            for (&v, &bits) in r.iter().zip(&l.width) {
                w.push(v, bits);
            }
        }
        w.align();
        assert_eq!(w.out.len(), l.rows_len(rows.len()));
        w.out.extend([0; 8]);
        for (i, r) in rows.iter().enumerate() {
            for (k, &v) in r.iter().enumerate() {
                assert_eq!(load(&w.out, i * l.row + l.at[k] as usize) as u32 & l.mask[k], v, "row {i} field {k}");
            }
        }
        // word numbers of every width
        for bits in 1..=32u8 {
            let vals: Vec<u32> = (0..50).map(|_| next() as u32 & mask(bits)).collect();
            let mut w = BitWriter::default();
            vals.iter().for_each(|&v| w.push(v, bits));
            w.align();
            assert_eq!(w.out.len(), (50 * bits as usize).div_ceil(8));
            w.out.extend([0; 8]);
            let mut out = [0u32; 50];
            copy_tokens(&w.out, bits as u32, &mut out);
            assert_eq!(&out[..], &vals[..], "{bits} bits");
        }
    }

    #[test]
    fn get_reads_what_the_loop_reads() {
        // every length at the 7-bit borders: padded, and cut off anywhere
        let mut values = vec![0u64, 1, u64::MAX];
        for k in 1..10 {
            let v = 1u64 << (7 * k);
            values.extend([v - 1, v, v + 1, v | ((v - 1) >> 1)]);
        }
        for &v in &values {
            let mut enc = Vec::new();
            put(v, &mut enc);
            for fill in [0x00u8, 0x7f, 0x80, 0xff] {
                for pad in 0..10 {
                    let mut b = enc.clone();
                    b.resize(enc.len() + pad, fill);
                    let mut p = 0;
                    assert_eq!((get(&b, &mut p), p), (v, enc.len()), "{v} and {pad} bytes of {fill:#x}");
                    same(&b, 0);
                }
            }
            for cut in 0..enc.len() {
                same(&enc[..cut], 0);
            }
        }
        // overlong and unterminated
        for n in 0..24 {
            let mut b = vec![0x80u8; n];
            same(&b, 0);
            b.push(1);
            same(&b, 0);
            b.extend([0xff; 9]);
            same(&b, 0);
        }
        // random bytes, read from every offset
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for round in 0..20_000u64 {
            let len = (next() % 40) as usize;
            // continuation bits set on 4, 8, 12 or 15 bytes in 16
            let more = [4, 8, 12, 15][(round % 4) as usize];
            let b: Vec<u8> = (0..len)
                .map(|_| {
                    let r = next();
                    (r as u8 & 0x7f) | if (r >> 8) % 16 < more { 0x80 } else { 0 }
                })
                .collect();
            for at in 0..=len {
                same(&b, at);
            }
        }
        // round trip of a stream
        let vals: Vec<u64> = (0..5000).map(|_| next() >> (next() % 64)).collect();
        let mut b = Vec::new();
        for &v in &vals {
            put(v, &mut b);
        }
        let mut p = 0;
        for &v in &vals {
            assert_eq!(get(&b, &mut p), v);
        }
        assert_eq!(p, b.len());
    }

    #[test]
    fn fc_zero_alloc_lookups_match_reference() {
        let mut words: Vec<String> = vec![
            "".into(),
            "a".into(),
            "aa".into(),
            "ab".into(),
            "berlin".into(),
            "berliner".into(),
            "berlinerstrasse".into(),
            "muenchen".into(),
            "münchen".into(),
            "wien".into(),
            "zürich".into(),
            "東京".into(),
            "東京都".into(),
            "a".repeat(70),
            format!("{}b", "a".repeat(70)),
            format!("{}c", "a".repeat(70)),
        ];
        // span multiple FC_BLOCK boundaries
        for i in 0..40u32 {
            words.push(format!("blk{i:03}"));
            words.push(format!("blk{i:03}x"));
        }
        words.sort();
        words.dedup();
        let refs: Vec<&str> = words.iter().map(|s| s.as_str()).collect();
        let mut secs = Sections::default();
        secs.begin(Sec::DictData).unwrap();
        let blocks = write_front_coded(&mut secs, &refs).unwrap();
        secs.end();
        let data = &secs.done[0].1;
        let fc = Fc { blocks: &blocks, data, len: refs.len() as u32 };

        for (i, &w) in refs.iter().enumerate() {
            assert_eq!(fc.find(w), Some(i as u32), "find({w:?})");
            assert_eq!(fc.lower_bound(w), i as u32, "lower_bound({w:?})");
        }
        for missing in ["!", "aaa", "berl", "berlins", "blk015a", "blk016a", "zz", "東", "zzzz", &"a".repeat(71)] {
            assert_eq!(fc.find(missing), None, "find missing({missing:?})");
            let want = refs.partition_point(|&w| w < missing) as u32;
            assert_eq!(fc.lower_bound(missing), want, "lower_bound missing({missing:?})");
        }
        for pfx in ["", "a", "ber", "blk01", "blk015", "mü", "東京", "zzz", &"a".repeat(70)] {
            let want_lo =
                refs.iter().position(|w| w.starts_with(pfx)).map(|i| i as u32).unwrap_or_else(|| refs.partition_point(|&w| w < pfx) as u32);
            let want_hi = refs.iter().rposition(|w| w.starts_with(pfx)).map(|i| (i + 1) as u32).unwrap_or(want_lo);
            assert_eq!(fc.prefix_range(pfx), (want_lo, want_hi), "prefix_range({pfx:?})");
        }
    }

    #[test]
    fn prefetch_map_bounds_budget_dedup_and_epoch() {
        // Tiny shards (< 1 MiB) allocate no bitmap and spend zero budget.
        let tiny = PrefetchMap::new(512 * 1024);
        assert!(tiny.is_disabled());
        let mut tiny_budget = 8;
        let mut calls = Vec::new();
        tiny.advise_range_with(512 * 1024, 0, 4096, &mut tiny_budget, |s, n| calls.push((s, n)));
        assert_eq!(tiny_budget, 8);
        assert!(calls.is_empty());

        // Synthetic 300 KiB file (= 5 chunks: 4×64 KiB + 44 KiB tail)
        let file_len = 300 * 1024;
        let pm = PrefetchMap {
            bits: PrefetchMap::alloc_bits(file_len, 12),
            shift: 12,
            epoch: AtomicU64::new(0),
            last_reset: AtomicU64::new(0),
            last_majflt: AtomicU64::new(10),
            opened: Instant::now(),
        };
        assert!(!pm.is_disabled());

        // Coalesces up to 32 contiguous cold 4 KiB chunks (128 KiB) into 1 call, 4 KiB aligned.
        let mut budget = 4;
        calls.clear();
        pm.advise_range_with(file_len, 4096, 200 * 1024, &mut budget, |s, n| calls.push((s, n)));
        assert_eq!(calls, vec![(4096, 128 * 1024)]);
        assert_eq!(budget, 3);

        // Second identical range hits warm fast path: zero calls, zero budget spent.
        calls.clear();
        pm.advise_range_with(file_len, 4096, 120 * 1024, &mut budget, |s, n| calls.push((s, n)));
        assert!(calls.is_empty());
        assert_eq!(budget, 3);

        // Out-of-bounds / zero-length / overflow clamping never exceeds `file_len`.
        calls.clear();
        pm.advise_range_with(file_len, file_len, 4096, &mut budget, |s, n| calls.push((s, n)));
        pm.advise_range_with(file_len, 0, 0, &mut budget, |s, n| calls.push((s, n)));
        pm.advise_range_with(file_len, 256 * 1024, usize::MAX, &mut budget, |s, n| calls.push((s, n)));
        assert_eq!(calls, vec![(256 * 1024, 44 * 1024)]);
        assert_eq!(budget, 2);

        // Budget == 0 does NOT mark cold chunks (chunks at 160..224 KiB remain unadvised).
        let mut zero_budget = 0;
        calls.clear();
        pm.advise_range_with(file_len, 160 * 1024, 64 * 1024, &mut zero_budget, |s, n| calls.push((s, n)));
        assert!(calls.is_empty());
        // Now advise 160..224 KiB with real budget -> still cold!
        pm.advise_range_with(file_len, 160 * 1024, 64 * 1024, &mut budget, |s, n| calls.push((s, n)));
        assert_eq!(calls, vec![(160 * 1024, 64 * 1024)]);
        assert_eq!(budget, 1);

        // Warm rollover with unchanged majflt preserves bits (zero syscalls on RAM-resident servers).
        pm.maybe_reset_at_with_faults(16, || Some(10));
        calls.clear();
        pm.advise_range_with(file_len, 4096, 64 * 1024, &mut budget, |s, n| calls.push((s, n)));
        assert!(calls.is_empty());
        assert_eq!(budget, 1);

        // Light fault rate waits for the slow window (16 ticks), then clears bitmap.
        pm.maybe_reset_at_with_faults(17, || Some(11));
        calls.clear();
        pm.advise_range_with(file_len, 0, 64 * 1024, &mut budget, |s, n| calls.push((s, n)));
        assert_eq!(calls, vec![(0, 64 * 1024)]);
        assert_eq!(budget, 0);

        // Heavy fault pressure (>= PREFETCH_HEAVY_FAULTS) resets immediately on the very next tick!
        pm.maybe_reset_at_with_faults(18, || Some(11 + PREFETCH_HEAVY_FAULTS));
        let mut b_heavy = 2;
        calls.clear();
        pm.advise_range_with(file_len, 0, 64 * 1024, &mut b_heavy, |s, n| calls.push((s, n)));
        assert_eq!(calls, vec![(0, 64 * 1024)]);
        assert_eq!(b_heavy, 1);

        // `mark_range` only marks completely covered 4 KiB chunks (leaves partial boundary chunks cold).
        pm.maybe_reset_at_with_faults(18 + PREFETCH_SLOW_TICKS, || None);
        pm.mark_range(file_len, 1024, 8192); // covers 1024..9216 -> only chunk 1 (4096..8192) is fully covered!
        let mut b2 = 4;
        calls.clear();
        pm.advise_range_with(file_len, 0, 12 * 1024, &mut b2, |s, n| calls.push((s, n)));
        assert_eq!(calls, vec![(0, 4096), (8192, 4096)]);
        assert_eq!(b2, 2);

        // `flush_run` clamps `run_end * page_size` overflow cleanly to `file_len` instead of wrapping to 0.
        let mut b3 = 2;
        calls.clear();
        let last_chunk = usize::MAX >> 12;
        PrefetchMap::flush_run(12, usize::MAX, last_chunk, last_chunk + 1, &mut b3, &mut |s, n| calls.push((s, n)));
        assert_eq!(calls, vec![(last_chunk << 12, usize::MAX - (last_chunk << 12))]);
        assert_eq!(b3, 1);

        // 16 KiB page kernel alignment deduplicates sub-page offsets without redundant `madvise` calls.
        let pm16 = PrefetchMap {
            bits: PrefetchMap::alloc_bits(file_len, 14),
            shift: 14,
            epoch: AtomicU64::new(0),
            last_reset: AtomicU64::new(0),
            last_majflt: AtomicU64::new(0),
            opened: Instant::now(),
        };
        let mut b16 = 4;
        calls.clear();
        pm16.advise_range_with(file_len, 0, 4096, &mut b16, |s, n| calls.push((s, n)));
        pm16.advise_range_with(file_len, 4096, 4096, &mut b16, |s, n| calls.push((s, n)));
        assert_eq!(calls, vec![(0, 16 * 1024)]);
        assert_eq!(b16, 3);

        // `wrap_grid_x` handles extreme i32 bounds without overflow.
        assert!((-18_000..18_000).contains(&wrap_grid_x(i32::MAX)));
        assert!((-18_000..18_000).contains(&wrap_grid_x(i32::MIN)));
    }
}
