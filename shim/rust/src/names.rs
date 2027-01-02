use crate::{config::*, patterns::*};
use fancy_regex::{Captures, Regex};
use std::sync::LazyLock;
macro_rules! rx {
    ($s:expr) => {{
        static R: LazyLock<Regex> = LazyLock::new(|| Regex::new($s).expect("fixed pattern"));
        &*R
    }};
}
macro_rules! sub {
    ($s:expr,$p:expr,$r:expr) => {
        rx!($p)
            .try_replacen(&$s, 0, $r)
            .map(|v| v.into_owned())
            .unwrap_or_else(|_| $s.to_string())
    };
}
pub fn fix(text: &str) -> String {
    if std::env::var("TARS_NAME_FIX").unwrap_or_default().trim() == "0"
        || env("NAME_FIX", "1").trim() == "0"
    {
        return text.into();
    }
    let mut s = sub!(text, ALWAYS, "TARS");
    if rx!(WHOLE).is_match(&s).unwrap_or(false) {
        return sub!(s, WHOLE, "${1}TARS${2}");
    }
    if !rx!(LIST).is_match(&s).unwrap_or(false) {
        s = sub!(s, START, "${1}TARS")
    }
    s = sub!(s, AFTER_HEY, "${1}TARS");
    s = sub!(s, AFTER_GREET, "${1}TARS");
    sub!(s, AFTER_COMMA, |c: &Captures| {
        let prefix = &s[..c.get(0).unwrap().start()];
        let start = rx!(SENTENCE_START)
            .find_iter(prefix)
            .flatten()
            .last()
            .map_or(0, |m| m.end());
        if prefix[start..].contains(',') {
            c[0].to_string()
        } else {
            format!("{}TARS", &c[1])
        }
    })
}
fn words(n: u64) -> String {
    let ones = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen";
    if n < 20 {
        return ones
            .split_whitespace()
            .nth(n as usize)
            .unwrap_or_default()
            .into();
    }
    for (scale, name) in [
        (1000000000, "billion"),
        (1000000, "million"),
        (1000, "thousand"),
        (100, "hundred"),
    ] {
        if n >= scale {
            let mut w = format!("{} {name}", words(n / scale));
            if !n.is_multiple_of(scale) {
                w += &format!(" {}", words(n % scale))
            }
            return w;
        }
    }
    let mut w = [
        "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ][(n / 10 - 2) as usize]
        .to_string();
    if !n.is_multiple_of(10) {
        w += &format!("-{}", words(n % 10))
    }
    w
}
fn digits(s: &str) -> String {
    s.chars()
        .filter_map(|x| x.to_digit(10))
        .map(|n| words(n as u64))
        .collect::<Vec<_>>()
        .join(" ")
}
fn number(s: &str) -> u64 {
    s.replace(',', "").parse().unwrap_or(0)
}
fn ordinal(n: u64) -> String {
    let s = words(n);
    let i = s.rfind([' ', '-']).map_or(0, |x| x + 1);
    let tail = match &s[i..] {
        "one" => "first",
        "two" => "second",
        "three" => "third",
        "five" => "fifth",
        "eight" => "eighth",
        "nine" => "ninth",
        "twelve" => "twelfth",
        v if v.ends_with('y') => return format!("{}ieth", &s[..s.len() - 1]),
        _ => return s + "th",
    };
    format!("{}{tail}", &s[..i])
}
fn pair(a: u64, b: u64) -> String {
    format!(
        "{} {}{}",
        words(a),
        if b < 10 { "oh " } else { "" },
        words(b)
    )
}
fn numbers(text: &str) -> String {
    if !text.chars().any(|x| x.is_numeric()) {
        return text.into();
    }
    let mut s = sub!(text, MONEY_RE, |c: &Captures| {
        let d = number(&c[1]);
        let b = c.get(2).map_or(0, |m| number(m.as_str()));
        let unit = |n, name: &str| format!("{} {name}{}", words(n), if n == 1 { "" } else { "s" });
        match (d, b) {
            (_, 0) => unit(d, "dollar"),
            (0, _) => unit(b, "cent"),
            _ => format!("{} and {}", unit(d, "dollar"), unit(b, "cent")),
        }
    });
    s = sub!(s, TIME_RE, |c: &Captures| {
        let (h, m) = (number(&c[1]), number(&c[2]));
        if h > 24 || m > 59 {
            return c[0].into();
        }
        let mut w = if m == 0 { words(h) } else { pair(h, m) };
        if let Some(t) = c.get(3) {
            w += if t.as_str().to_lowercase().starts_with('a') {
                " a m"
            } else {
                " p m"
            }
        } else if m == 0 {
            w += " o'clock"
        }
        w
    });
    s = sub!(s, PHONE_RE, |c: &Captures| c
        .iter()
        .skip(1)
        .flatten()
        .map(|m| digits(m.as_str()))
        .collect::<Vec<_>>()
        .join(", "));
    s = sub!(s, GROUPED_RE, |c: &Captures| words(number(&c[0])));
    s = sub!(s, DECIMAL_RE, |c: &Captures| format!(
        "{} point {}",
        words(number(&c[1])),
        digits(&c[2])
    ));
    s = sub!(s, PERCENT_RE, |c: &Captures| format!(
        "{} percent",
        words(number(&c[1]))
    ));
    s = sub!(s, ORDINAL_RE, |c: &Captures| ordinal(number(&c[1])));
    s = sub!(s, r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", " ");
    sub!(s, DIGITS_RE, |c: &Captures| {
        let d = &c[0];
        let n = number(d);
        if d.len() == 4 && (1900..=2099).contains(&n) {
            if n.is_multiple_of(100) {
                format!("{} hundred", words(n / 100))
            } else if (2001..2010).contains(&n) {
                words(n)
            } else {
                pair(n / 100, n % 100)
            }
        } else if d.len() >= 4 || (d.len() > 1 && d.starts_with('0')) {
            digits(d)
        } else {
            words(n)
        }
    })
}
pub fn pronounce(text: &str) -> String {
    let mut s = if enabled("SPEAK_NUMBERS") {
        numbers(text)
    } else {
        text.into()
    };
    s = sub!(
        s,
        r"[\p{So}\p{Sk}\p{Co}\p{Cn}\u200d\u20e3*_\x60#~\uFE00-\uFE0F]",
        ""
    );
    s = sub!(s, r"\s{2,}", " ");
    if !s.chars().any(char::is_alphanumeric) {
        return String::new();
    }
    if std::env::var("TTS_PRONOUNCE_FIX")
        .unwrap_or_default()
        .trim()
        != "0"
    {
        s = sub!(s, r"\b(VAC|Vac)\b", "Vack");
        s = sub!(s, r"\b(TARS|Tars)\b", "Tars")
    }
    s.trim().into()
}
#[test]
fn speech() {
    assert_eq!(
        fix("Hey stars how are you, Tarz?"),
        "Hey TARS how are you, TARS?"
    );
    assert_eq!(fix("sun, moon, stars."), "sun, moon, stars.");
    assert_eq!(fix("Taurus."), "TARS.");
    assert_eq!(
        pronounce("VAC TARS $12.50 at 3:05 PM"),
        "Vack Tars twelve dollars and fifty cents at three oh five p m"
    );
    assert_eq!(
        numbers("21st 2026 12%"),
        "twenty-first twenty twenty-six twelve percent"
    )
}
