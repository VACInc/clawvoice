pub const ALWAYS: &str = r#"(?i)(?<![\w'’])(?:tars|tarz|tarrs|tarss|terz|taris)(?![\w'’])"#;
pub const WHOLE: &str = r#"(?i)^(\W*)(?!star\W*$)(?:stars?|nars|tors|taras|terse|taurus|taz|tsars?|czars?|tar['’]s|tar)(\W*)$"#;
pub const START: &str = r#"(?i)^(\s*)(?:stars?|nars|tors|taras|terse|taurus|taz|tsars?|czars?|tar['’]s|tar)(?=\s*[,?!])"#;
pub const AFTER_GREET: &str = r#"(?i)((?<![\w'’])(?:hey|hi|hello|yo|ok|okay|thanks|thank\s+you|cheers|bye|goodbye|good\s+(?:morning|night|evening|afternoon)|sorry|please|alright|all\s+right)[\s,]+)(?:stars?|nars|tors|taras|terse|taurus|taz|tsars?|czars?|tar['’]s|tar)(?=\s*(?:[.?!,;:]|$))"#;
pub const AFTER_HEY: &str = r#"(?i)((?<![\w'’])(?:hey|hi|hello|yo)\s+)(?:stars?|nars|tors|taras|terse|taurus|taz|tsars?|czars?|tar['’]s|tar)(?![\w'’])"#;
pub const AFTER_COMMA: &str = r#"(?i)(,\s*)(?:stars?|nars|tors|taras|terse|taurus|taz|tsars?|czars?|tar['’]s|tar)(?=\s*(?:[.?!]|$))"#;
pub const SENTENCE_START: &str = r#"[.?!]\s+"#;
pub const LIST: &str = r#"(?i),\s*(?:and|or)\s"#;
pub const MONEY_RE: &str = r#"\$\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{2}))?(?!\d)"#;
pub const TIME_RE: &str =
    r#"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])(?:\s?([AaPp]\.[Mm]\.|[AaPp]\s?[Mm])(?![A-Za-z]))?"#;
pub const PHONE_RE: &str =
    r#"(?<![\d])(?:\+?(1)[\s.-]?)?\(?(\d{3})\)?[\s.-]?(\d{3})[\s.-](\d{4})(?!\d)"#;
pub const GROUPED_RE: &str = r#"(?<![\d,])\d{1,3}(?:,\d{3})+(?![\d,]\d)"#;
pub const DECIMAL_RE: &str = r#"(?<![\d.])(\d+)\.(\d+)(?![\d.]\d)"#;
pub const PERCENT_RE: &str = r#"(?<!\d)(\d+)\s?%"#;
pub const ORDINAL_RE: &str = r#"(?i)(?<!\d)(\d+)(?:st|nd|rd|th)\b"#;
pub const DIGITS_RE: &str = r#"\d+"#;
pub const BLOCKS: &[(&str, &str)] = &[
    ("unlock", r"(?i)\bunlock(?:ing|ed)?\b"),
    ("disarm", r"(?i)\bdisarm(?:ing|ed)?\b"),
    (
        "garage",
        r"(?i)\bopen(?:ing)?\b.*\bgarage\b|\bgarage\b.*\bopen(?:ing)?\b",
    ),
    (
        "alarm",
        r"(?i)\b(?:disable|turn\s+off|deactivate)\b.*\balarm\b",
    ),
    (
        "destructive",
        r"(?i)\b(?:reboot|restart|wipe|delete|factory\s+reset)\b",
    ),
];
