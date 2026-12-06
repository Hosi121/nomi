// Read one event at a time. A task-switch trace can be much larger than the
// histogram or the one execution lane the caller wants to inspect.
use anyhow::Result;
use serde::de::{DeserializeSeed, Error, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::Value;
use std::{fmt, fs::File, io::BufReader, path::Path};

pub fn events(path: &Path, mut visit: impl FnMut(Value) -> Result<()>) -> Result<()> {
    let mut de = serde_json::Deserializer::from_reader(BufReader::new(File::open(path)?));
    Events(&mut visit).deserialize(&mut de)?;
    de.end()?;
    Ok(())
}

struct Events<'a, F>(&'a mut F);

impl<'de, F: FnMut(Value) -> Result<()>> DeserializeSeed<'de> for Events<'_, F> {
    type Value = ();
    fn deserialize<D: serde::Deserializer<'de>>(self, de: D) -> Result<(), D::Error> {
        de.deserialize_any(self)
    }
}

impl<'de, F: FnMut(Value) -> Result<()>> Visitor<'de> for Events<'_, F> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a trace event array or an object containing traceEvents")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while let Some(event) = seq.next_element()? {
            (self.0)(event).map_err(A::Error::custom)?;
        }
        Ok(())
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut found = false;
        while let Some(key) = map.next_key::<String>()? {
            if key == "traceEvents" {
                if found {
                    return Err(A::Error::duplicate_field("traceEvents"));
                }
                map.next_value_seed(Events(&mut *self.0))?;
                found = true;
            } else {
                map.next_value::<IgnoredAny>()?;
            }
        }
        if !found {
            return Err(A::Error::missing_field("traceEvents"));
        }
        Ok(())
    }
}
