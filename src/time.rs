//! UTC instants and durations with microsecond resolution (the resolution of the Parquet output).

use std::fmt;
use std::ops::{Add, Sub};

use chrono::{DateTime, NaiveDate, NaiveDateTime, SecondsFormat, Utc};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::error::{Error, Result};

pub const MICROS_PER_DAY: i64 = 86_400_000_000;
pub const DAYS_PER_YEAR: f64 = 365.25;

/// An instant: microseconds since the Unix epoch, UTC.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Ts(pub i64);

/// A signed duration in microseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Span(pub i64);

impl Span {
    pub const ZERO: Span = Span(0);

    /// `days` rounded to the nearest microsecond.
    #[must_use]
    pub fn days(days: f64) -> Span {
        Span((days * MICROS_PER_DAY as f64).round() as i64)
    }

    #[must_use]
    pub fn as_days(self) -> f64 {
        self.0 as f64 / MICROS_PER_DAY as f64
    }
}

impl Add<Span> for Ts {
    type Output = Ts;
    fn add(self, span: Span) -> Ts {
        Ts(self.0 + span.0)
    }
}

impl Sub<Ts> for Ts {
    type Output = Span;
    fn sub(self, other: Ts) -> Span {
        Span(self.0 - other.0)
    }
}

impl Ts {
    #[must_use]
    pub fn from_ymd(year: i32, month: u32, day: u32) -> Ts {
        let date = NaiveDate::from_ymd_opt(year, month, day).expect("valid calendar date");
        Ts(date.and_hms_opt(0, 0, 0).expect("midnight").and_utc().timestamp_micros())
    }

    /// Parse RFC 3339 / ISO 8601. Times without an offset (and bare dates) are taken as UTC.
    pub fn parse(text: &str) -> Result<Ts> {
        let text = text.trim();
        if let Ok(t) = DateTime::parse_from_rfc3339(text) {
            return Ok(Ts(t.timestamp_micros()));
        }
        for format in ["%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%d %H:%M:%S%.f"] {
            if let Ok(t) = NaiveDateTime::parse_from_str(text, format) {
                return Ok(Ts(t.and_utc().timestamp_micros()));
            }
        }
        if let Ok(d) = NaiveDate::parse_from_str(text, "%Y-%m-%d") {
            return Ok(Ts(d.and_hms_opt(0, 0, 0).expect("midnight").and_utc().timestamp_micros()));
        }
        Err(Error::Invalid(format!("Cannot parse timestamp {text:?}")))
    }

    /// ISO 8601 with an explicit `+00:00` offset and only as many fractional digits as needed.
    #[must_use]
    pub fn to_iso(self) -> String {
        DateTime::<Utc>::from_timestamp_micros(self.0)
            .expect("timestamp in range")
            .to_rfc3339_opts(SecondsFormat::AutoSi, false)
    }

    /// Elapsed days since `start` (negative if earlier).
    #[must_use]
    pub fn days_since(self, start: Ts) -> f64 {
        (self - start).as_days()
    }

    #[must_use]
    pub fn plus_days(self, days: f64) -> Ts {
        self + Span::days(days)
    }
}

impl fmt::Display for Ts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_iso())
    }
}

impl Serialize for Ts {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_iso())
    }
}

impl<'de> Deserialize<'de> for Ts {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Ts, D::Error> {
        let text = String::deserialize(deserializer)?;
        Ts::parse(&text).map_err(serde::de::Error::custom)
    }
}
