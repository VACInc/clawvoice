use serde_json::{Value, json};
use tars_realtime_shim::{names, phone::Filter, protocol::*, vad::Vad};

#[test]
fn mixed_format_precedence_and_disabled_stt() {
    let mut s = session("test");
    let update_event = json!({
        "audio":{"input":{"format":{"type":"audio/pcm","rate":24000}},
                 "output":{"format":{"type":"audio/pcmu"}}},
        "input_audio_format":"ulaw","input_audio_transcription":null,
        "turn_detection":{"create_response":false}
    });
    update(&mut s, &update_event).unwrap();
    assert_eq!(s["audio"]["input"]["format"], json!({"type":"audio/pcmu"}));
    assert_eq!(s["output_audio_format"], "g711_ulaw");
    assert_eq!(s["audio"]["input"]["transcription"], Value::Null);
    assert_eq!(s["turn_detection"], s["audio"]["input"]["turn_detection"]);
    assert_eq!(s["turn_detection"]["threshold"], 0.5);
    assert_eq!(s["turn_detection"]["create_response"], false);
}

#[test]
fn error_correlates_to_request_and_cancel_has_details() {
    let e = error(
        "unsupported",
        "unsupported_event",
        &json!({"event_id":"request"}),
    );
    assert_eq!(e["error"]["event_id"], "request");
    let done = response("resp", "cancelled", vec![]);
    assert_eq!(
        done["response"]["status_details"],
        json!({"type":"cancelled"})
    );
    assert_eq!(done["type"], "response.done");
}

#[test]
fn malformed_session_documents_do_not_panic() {
    for v in [
        json!(42),
        json!([]),
        json!([{}]),
        json!(false),
        Value::Null,
        json!(""),
        json!({"type":42,"rate":[]}),
    ] {
        let mut s = session("");
        let _ = update(
            &mut s,
            &json!({"audio":v,"tools":[v],"turn_detection":v,"input_audio_format":v}),
        );
        let _ = text(&v);
        assert!(s["audio"].is_object());
    }
}

#[test]
fn phone_to_energy_vad_with_uneven_network_chunks() {
    let mut wire = vec![0xce; 800];
    wire.extend([255; 4800]);
    let mut decoder = Filter::default();
    let mut v = Vad::new(None);
    v.threshold(0.2);
    let mut events = vec![];
    for chunk in wire.chunks(157) {
        events.extend(v.feed(&decoder.up(chunk)).unwrap())
    }
    assert_eq!(events, [(true, 0), (false, 100)]);
    v.reset();
    assert_eq!(v.voiced(), 0);
}

#[test]
fn normalized_speech_stays_separate_from_the_transcript() {
    let transcript = names::fix("Hey Stars, is VAC here?");
    assert_eq!(transcript, "Hey TARS, is VAC here?");
    assert_eq!(names::pronounce(&transcript), "Hey Tars, is Vack here?");
    assert_eq!(names::pronounce("👋🏻✨"), "");
    assert_eq!(
        names::pronounce("Confirmation 0042."),
        "Confirmation zero zero four two."
    );
    assert_eq!(
        names::pronounce("Call (555) 123-4567 now"),
        "Call five five five, one two three, four five six seven now"
    );
}
