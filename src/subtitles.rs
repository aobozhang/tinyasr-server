use serde_json::{Value, json};
use tinyasr::Word;

#[derive(Clone, Debug, PartialEq)]
pub struct Cue {
    pub start: f32,
    pub end: f32,
    pub text: String,
}

const MAX_CUE_CHARS: usize = 84;
pub const WRAP_CHARS: usize = 42;
const MAX_CUE_SECONDS: f32 = 7.0;
const PAUSE_SPLIT_SECONDS: f32 = 0.8;

/// Turns TinyASR sentence pieces into subtitle cues, splitting long pieces on pauses, length or
/// sentence ends. Timings stay tied to the words they cover.
pub fn cues_from_words(pieces: &[Vec<Word>]) -> Vec<Cue> {
    let mut cues = Vec::new();
    for piece in pieces {
        let words: Vec<&Word> = piece.iter().filter(|w| !w.text.trim().is_empty()).collect();
        if words.is_empty() {
            continue;
        }
        let mut current: Vec<&Word> = Vec::new();
        let mut chars = 0usize;
        for word in words {
            let text_chars = word.text.trim().chars().count();
            let separator = usize::from(!current.is_empty() && !word.join);
            if !current.is_empty() {
                let previous_end = current.last().map(|w| w.end).unwrap_or(0.0);
                let gap = word.start - previous_end;
                let span = word.end - current[0].start;
                let ends_sentence = current
                    .last()
                    .map(|w| ends_sentence(w.text.trim()))
                    .unwrap_or(false);
                if chars + separator + text_chars > MAX_CUE_CHARS
                    || span > MAX_CUE_SECONDS
                    || gap > PAUSE_SPLIT_SECONDS
                    || (ends_sentence && gap > 0.3)
                {
                    push_cue(&mut cues, &current);
                    current.clear();
                    chars = 0;
                }
            }
            chars += text_chars + separator;
            current.push(word);
        }
        if !current.is_empty() {
            push_cue(&mut cues, &current);
        }
    }
    cues
}

fn ends_sentence(text: &str) -> bool {
    matches!(
        text.chars().last(),
        Some('.' | '?' | '!' | '。' | '？' | '！' | '…' | ';' | '；')
    )
}

fn join_words(words: &[&Word]) -> String {
    let mut out = String::new();
    for (index, word) in words.iter().enumerate() {
        if index > 0 && !word.join {
            out.push(' ');
        }
        out.push_str(word.text.trim());
    }
    out
}

fn push_cue(cues: &mut Vec<Cue>, words: &[&Word]) {
    let text = join_words(words);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }
    let start = words.iter().map(|w| w.start).fold(f32::INFINITY, f32::min).max(0.0);
    let end = words.iter().map(|w| w.end).fold(0.0_f32, f32::max);
    cues.push(Cue {
        start,
        end: end.max(start + 0.05),
        text: wrap_lines(trimmed, WRAP_CHARS),
    });
}

/// Wraps text into lines of at most `max_chars` characters, breaking at spaces for spaced
/// scripts and at character boundaries otherwise.
pub fn wrap_lines(text: &str, max_chars: usize) -> String {
    let text = text.trim();
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() > 1 {
        let mut lines: Vec<String> = Vec::new();
        let mut line = String::new();
        for word in words {
            let length = line.chars().count();
            if !line.is_empty() && length + 1 + word.chars().count() > max_chars {
                lines.push(std::mem::take(&mut line));
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
        }
        if !line.is_empty() {
            lines.push(line);
        }
        return lines.join("\n");
    }
    let chars: Vec<char> = text.chars().collect();
    chars
        .chunks(max_chars)
        .map(|chunk| chunk.iter().collect::<String>())
        .collect::<Vec<_>>()
        .join("\n")
}

fn timestamp(seconds: f32, separator: char) -> String {
    let ms = (seconds.max(0.0) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02}{separator}{:03}",
        ms / 3_600_000,
        (ms / 60_000) % 60,
        (ms / 1000) % 60,
        ms % 1000
    )
}

pub fn format_srt(cues: &[Cue]) -> String {
    let mut out = String::new();
    let mut index = 1;
    for cue in cues {
        let text = cue.text.trim();
        if text.is_empty() {
            continue;
        }
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            index,
            timestamp(cue.start, ','),
            timestamp(cue.end, ','),
            text
        ));
        index += 1;
    }
    out
}

pub fn format_vtt(cues: &[Cue]) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for cue in cues {
        let text = cue.text.trim();
        if text.is_empty() {
            continue;
        }
        out.push_str(&format!(
            "{} --> {}\n{}\n\n",
            timestamp(cue.start, '.'),
            timestamp(cue.end, '.'),
            text
        ));
    }
    out
}

pub fn plain_text(cues: &[Cue]) -> String {
    cues.iter()
        .map(|cue| cue.text.replace('\n', " "))
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_string()
}

pub fn verbose_json(cues: &[Cue], language: &str, duration: f32) -> Value {
    let segments: Vec<Value> = cues
        .iter()
        .enumerate()
        .filter(|(_, cue)| !cue.text.trim().is_empty())
        .map(|(index, cue)| {
            json!({
                "id": index,
                "start": cue.start,
                "end": cue.end,
                "text": cue.text.replace('\n', " "),
            })
        })
        .collect();
    json!({
        "task": "transcribe",
        "language": language,
        "duration": duration,
        "text": plain_text(cues),
        "segments": segments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, start: f32, end: f32, join: bool) -> Word {
        Word { text: text.to_string(), start, end, join }
    }

    #[test]
    fn builds_one_cue_per_sentence_piece() {
        let pieces = vec![
            vec![word("Hello", 0.0, 0.4, false), word("world.", 0.5, 0.9, false)],
            vec![word("Second", 1.5, 2.0, false), word("line.", 2.1, 2.5, false)],
        ];
        let cues = cues_from_words(&pieces);
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].text, "Hello world.");
        assert_eq!(cues[0].start, 0.0);
        assert_eq!(cues[0].end, 0.9);
        assert_eq!(cues[1].text, "Second line.");
    }

    #[test]
    fn joins_words_without_spaces_when_requested() {
        let pieces = vec![vec![
            word("你", 0.0, 0.2, false),
            word("好", 0.2, 0.4, true),
        ]];
        let cues = cues_from_words(&pieces);
        assert_eq!(cues[0].text, "你好");
    }

    #[test]
    fn splits_long_pieces_at_pauses_and_length() {
        let mut words = Vec::new();
        for i in 0..30 {
            let start = i as f32 * 0.2;
            words.push(word(&format!("word{i}"), start, start + 0.15, false));
        }
        let cues = cues_from_words(&[words]);
        assert!(cues.len() > 1);
        assert!(cues.iter().all(|c| c.text.replace('\n', " ").chars().count() <= 84));
        for pair in cues.windows(2) {
            assert!(pair[0].end <= pair[1].start + 0.001);
        }
    }

    #[test]
    fn srt_and_vtt_keep_separators_and_unicode() {
        let cues = vec![Cue { start: 0.125, end: 61.5, text: "Привет".into() }];
        assert_eq!(
            format_srt(&cues),
            "1\n00:00:00,125 --> 00:01:01,500\nПривет\n\n"
        );
        assert_eq!(
            format_vtt(&cues),
            "WEBVTT\n\n00:00:00.125 --> 00:01:01.500\nПривет\n\n"
        );
    }

    #[test]
    fn verbose_json_reports_language_and_segments() {
        let cues = vec![Cue { start: 0.0, end: 1.0, text: "Hi".into() }];
        let value = verbose_json(&cues, "en", 1.0);
        assert_eq!(value["language"], "en");
        assert_eq!(value["segments"][0]["text"], "Hi");
    }

    #[test]
    fn wraps_latin_at_spaces_and_cjk_at_character_boundaries() {
        let latin = wrap_lines("one two three four five six seven eight nine ten", 12);
        assert!(latin.lines().all(|line| line.chars().count() <= 12));
        let cjk = wrap_lines("一二三四五六七八九十", 4);
        assert_eq!(cjk, "一二三四\n五六七八\n九十");
    }
}
