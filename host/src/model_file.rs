//! The SD example accepts one file or a logical file split into FAT 8.3 names.
use anyhow::{Context, Result, ensure};
use std::{
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

const MAX_PARTS: usize = 1000;
const MAX_PART_BYTES: u64 = 1024 * 1024 * 1024;

fn part(dir: &Path, index: usize) -> PathBuf {
    dir.join(format!("MODEL.{index:03}"))
}

pub struct PartWriter<'a> {
    dir: &'a Path,
    capacity: u64,
    file: Option<File>,
    remaining: u64,
    pub bytes: u64,
}

impl<'a> PartWriter<'a> {
    pub fn new(dir: &'a Path, capacity: u64) -> Result<Self> {
        ensure!(
            (1..=MAX_PART_BYTES).contains(&capacity),
            "part size exceeds SD seek range"
        );
        Ok(Self {
            dir,
            capacity,
            file: None,
            remaining: 0,
            bytes: 0,
        })
    }
}

impl Write for PartWriter<'_> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if data.is_empty() {
            return Ok(0);
        }
        if self.remaining == 0 {
            let index = self.bytes / self.capacity;
            if index >= MAX_PARTS as u64 {
                return Err(io::Error::other("model exceeds 1000 SD parts"));
            }
            self.file = Some(File::create_new(part(self.dir, index as usize))?);
            self.remaining = self.capacity;
        }
        let max = self.remaining as usize;
        let n = self
            .file
            .as_mut()
            .unwrap()
            .write(&data[..data.len().min(max)])?;
        self.remaining -= n as u64;
        self.bytes += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        if let Some(file) = &mut self.file {
            file.flush()?;
        }
        Ok(())
    }
}

pub struct ModelFile {
    file: File,
    dir: PathBuf,
    part_bytes: u64,
    current: usize,
    physical_pos: u64,
    pos: u64,
    size: u64,
}

impl ModelFile {
    pub fn open(path: &Path) -> Result<Self> {
        let segmented = path.is_dir();
        let first = if segmented {
            part(path, 0)
        } else {
            path.to_owned()
        };
        let file = File::open(&first).with_context(|| format!("open {}", first.display()))?;
        let first_len = file.metadata()?.len();
        let mut size = first_len;
        if segmented {
            ensure!(
                (1..=MAX_PART_BYTES).contains(&first_len),
                "invalid first SD part"
            );
            let mut indices = Vec::new();
            for entry in fs::read_dir(path)? {
                let entry = entry?;
                let name = entry.file_name();
                if let Some(ext) = name.to_str().and_then(|s| s.strip_prefix("MODEL."))
                    && ext.len() == 3
                    && ext.bytes().all(|c| c.is_ascii_digit())
                {
                    indices.push(ext.parse::<usize>()?);
                }
            }
            indices.sort_unstable();
            for (expected, &index) in indices.iter().enumerate().skip(1) {
                ensure!(expected == index, "missing MODEL.{expected:03}");
                let len = fs::metadata(part(path, index))?.len();
                ensure!(
                    len > 0 && len <= first_len && (index + 1 == indices.len() || len == first_len),
                    "invalid MODEL.{index:03} length"
                );
                size += len;
            }
        }
        Ok(Self {
            file,
            dir: path.to_owned(),
            part_bytes: first_len.max(1),
            current: 0,
            physical_pos: 0,
            pos: 0,
            size,
        })
    }

    pub fn len(&self) -> u64 {
        self.size
    }
}

impl Read for ModelFile {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() || self.pos >= self.size {
            return Ok(0);
        }
        let index = (self.pos / self.part_bytes) as usize;
        let local = self.pos % self.part_bytes;
        if self.current != index {
            self.file = File::open(part(&self.dir, index))?;
            self.current = index;
            self.physical_pos = 0;
        }
        if self.physical_pos != local {
            self.file.seek(SeekFrom::Start(local))?;
        }
        let limit = (self.part_bytes - local)
            .min(self.size - self.pos)
            .min(out.len() as u64) as usize;
        let n = self.file.read(&mut out[..limit])?;
        self.physical_pos = local + n as u64;
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for ModelFile {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let offset = match to {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::End(n) => self.size.checked_add_signed(n),
            SeekFrom::Current(n) => self.pos.checked_add_signed(n),
        };
        self.pos = offset.ok_or(io::ErrorKind::InvalidInput)?;
        Ok(self.pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_part_reads_seeks_and_invalid_middle_size() {
        let dir = tempfile::tempdir().unwrap();
        let mut out = PartWriter::new(dir.path(), 4).unwrap();
        out.write_all(b"abcdefghijkl").unwrap();
        out.write_all(&[]).unwrap();
        out.flush().unwrap();
        assert_eq!(out.bytes, 12);
        drop(out);
        assert!(!part(dir.path(), 3).exists());
        let mut input = ModelFile::open(dir.path()).unwrap();
        input.seek(SeekFrom::Start(3)).unwrap();
        let mut fragment = [0; 6];
        input.read_exact(&mut fragment).unwrap();
        assert_eq!(&fragment, b"defghi");
        input.seek(SeekFrom::End(-9)).unwrap();
        input.read_exact(&mut fragment).unwrap();
        assert_eq!(&fragment, b"defghi");
        fs::write(part(dir.path(), 1), b"x").unwrap();
        assert!(ModelFile::open(dir.path()).is_err());
        fs::remove_file(part(dir.path(), 1)).unwrap();
        assert!(ModelFile::open(dir.path()).is_err());
    }
    #[test]
    fn offsets_past_four_gib_and_crossing_the_boundary() {
        let dir = tempfile::tempdir().unwrap();
        for i in 0..4 {
            let mut f = File::create(part(dir.path(), i)).unwrap();
            f.seek(SeekFrom::Start(MAX_PART_BYTES - 1)).unwrap();
            f.write_all(&[i as u8]).unwrap();
        }
        fs::write(part(dir.path(), 4), [42, 43]).unwrap();
        let mut input = ModelFile::open(dir.path()).unwrap();
        assert_eq!(input.len(), (1u64 << 32) + 2);
        input.seek(SeekFrom::Start((1u64 << 32) - 1)).unwrap();
        let mut bytes = [0; 3];
        input.read_exact(&mut bytes).unwrap();
        assert_eq!(bytes, [3, 42, 43]);
    }
}
