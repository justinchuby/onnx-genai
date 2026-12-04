use super::*;

fn media_fixture(mode: &str, order: &str, spoken: &str) -> tempfile::TempDir {
    let root=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/onnx_genai_workflows/decision_sets_media");
    let dir=tempfile::tempdir().unwrap();
    for name in ["tokenizer.json","model.onnx.textproto","model-spoken.onnx.textproto","white.png","black.png"] { std::fs::copy(root.join(name),dir.path().join(name)).unwrap(); }
    let mut metadata:serde_json::Value=serde_json::from_slice(&std::fs::read(root.join("inference_metadata.json")).unwrap()).unwrap();
    let decision=&mut metadata["profiles"]["decision_head"]["decision"];
    decision["set"]["execution"]=if mode=="joint" { serde_json::json!({"mode":"joint"}) } else { serde_json::json!({"mode":"packed","max_questions":2,"spoken":spoken}) };
    decision["set"]["media_order"]=serde_json::json!(order);
    if order=="declared_mixed" { decision["media"]=serde_json::json!([{"kind":"audio","input":"state.audio"},{"kind":"image","input":"state.image"}]); }
    std::fs::write(dir.path().join("inference_metadata.json"),serde_json::to_vec(&metadata).unwrap()).unwrap();dir
}
fn wave(frames:usize) -> Arc<[u8]> {
    onnx_genai_preprocess::audio::encode_wav_pcm16(&vec![0.25;frames],16000,1).unwrap().into()
}
fn image(dir:&std::path::Path) -> Arc<[u8]> {std::fs::read(dir.join("white.png")).unwrap().into()}
fn media_request(engine:&Engine,picture:&Arc<[u8]>,audio:&Arc<[u8]>) -> DecisionBatchRequest {
    let mut batch=request(engine,"world");
    // Deliberately audio before image. Only explicit grouped_kinds may reorder.
    batch.media=vec![DecisionMedia::audio(audio.clone()),DecisionMedia::image(picture.clone())];batch
}
fn state_shift(picture:&[u8],audio:&[u8]) -> f64 {
    picture.iter().map(|x|f64::from(*x)).sum::<f64>()*1e-5+audio.iter().map(|x|f64::from(*x)).sum::<f64>()*2e-6
}

#[test]
fn native_joint_media_order_is_explicit_and_consumed_by_real_distinct_image_audio_ports() {
    for order in ["declared_mixed","grouped_kinds"] {
        let dir=media_fixture("joint",order,"reject");let mut engine=engine(dir.path());let picture=image(dir.path());let audio=wave(64);
        let result=engine.decide_batch(media_request(&engine,&picture,&audio)).unwrap();let(expected,usage)=media_reference(false,false,5,false,false,&[state_shift(&picture,&audio)]);assert_numeric(&result,&expected,usage);assert_eq!(engine.native_component_run_count(),Some(1));
        let mut reversed=media_request(&engine,&picture,&audio);reversed.media.reverse();
        if order=="declared_mixed" {let error=match engine.decide_batch(reversed){Ok(_)=>panic!("declared order must not be changed implicitly"),Err(error)=>error};assert!(format!("{error:#}").contains("media"));assert_eq!(engine.native_component_run_count(),Some(1));}
        else {let result=engine.decide_batch(reversed).unwrap();assert_numeric(&result,&expected,usage);assert_eq!(engine.native_component_run_count(),Some(2));}
    }
}
#[test]
fn native_any_spoken_question_uses_only_the_declared_whole_request_independent_fallback() {
    for policy in ["independent","reject"] {
        let dir=media_fixture("packed","grouped_kinds",policy);let mut engine=engine(dir.path());let picture=image(dir.path());let audio=wave(64);let spoken=wave(96);let mut batch=media_request(&engine,&picture,&audio);let contract=Arc::new(decision_contract(engine.metadata()).unwrap().unwrap());
        batch.questions[1]=DecisionBatchQuestion {question:DecisionQuestion::from_value(&contract,serde_json::json!({"type":"score","instructions":{"type":"input_audio"},"criteria":["hello","world","the"]}),NonZeroUsize::new(3).unwrap()).unwrap(),spoken:Some(spoken.clone())};
        if policy=="reject" {let error=match engine.decide_batch(batch){Ok(_)=>panic!("spoken reject must prevent execution"),Err(error)=>error};assert!(format!("{error:#}").contains("spoken=reject"));assert!(error.is::<crate::decision::DecisionPreparationError>());assert_eq!(engine.native_component_run_count(),Some(0));}
        else {let result=engine.decide_batch(batch).unwrap();let shift=state_shift(&picture,&audio);let spoken_shift=spoken.iter().map(|x|f64::from(*x)).sum::<f64>()*3e-6;let(expected,usage)=media_reference(false,false,5,false,true,&[shift,shift+spoken_shift,shift]);assert_eq!(usage,16);assert_numeric(&result,&expected,usage);assert_eq!(engine.native_component_run_count(),Some(3));}
    }
}
#[test]
fn native_media_phase_admission_refuses_before_forward_and_permits_healthy_retry() {
    let dir=media_fixture("joint","grouped_kinds","reject");let mut engine=engine(dir.path());let picture=image(dir.path());let audio=wave(16000);let memory=engine.governor().memory().clone();let holder=crate::engine::memory_plan::Holder::Activations;
    let blocker=memory.reserve(Tier::Host,memory.available(Tier::Host)-64,holder.role(),holder.id()).unwrap();let error=match engine.decide_batch(media_request(&engine,&picture,&audio)){Ok(_)=>panic!("large media phase must be refused"),Err(error)=>error};assert!(format!("{error:#}").contains("decision batch input staging"));assert_eq!(engine.native_component_run_count(),Some(0));drop(blocker);
    let result=engine.decide_batch(media_request(&engine,&picture,&audio)).unwrap();let(expected,usage)=media_reference(false,false,5,false,false,&[state_shift(&picture,&audio)]);assert_numeric(&result,&expected,usage);assert_eq!(engine.native_component_run_count(),Some(1));
}
fn media_reference(
    packed: bool,
    bidirectional: bool,
    first: u32,
    multi_label: bool,
    independent: bool,
    offsets: &[f64],
) -> (Vec<Vec<f64>>, usize) {
    let groups = if independent { vec![0..1,1..2,2..3] } else if packed { vec![0..2,2..3] } else { std::iter::once(0..3).collect::<Vec<_>>() };
    let options = [vec![4u32, 5], vec![4u32, 5, 6], vec![4u32, 5]];
    let mut answer = Vec::new();
    let mut usage = 0;
    for (group_index, group) in groups.into_iter().enumerate() {
        let mut values = vec![0.0];
        let mut scopes = vec![0usize];
        let mut positions = Vec::new();
        for original in group.clone() {
            let scope = original + 1;
            let instruction = if original == 0 { first } else { 5 };
            let prefix_scale = [2.0, 3.0, 4.0][original];
            values.push((f64::from(instruction) - 4.0) / 8.0 * prefix_scale);
            scopes.push(scope);
            for &id in &options[original] {
                values.push((f64::from(id) - 4.0) / 8.0 * 5.0);
                scopes.push(scope);
            }
            values.push(0.25 * 6.0);
            scopes.push(scope);
            positions.push(values.len() - 1);
        }
        usage += values.len();
        for (local, original) in group.enumerate() {
            let position = positions[local];
            let allowed = (0..values.len())
                .filter(|&key| {
                    (bidirectional || key <= position)
                        && (!packed || scopes[key] == 0 || scopes[key] == original + 1)
                })
                .collect::<Vec<_>>();
            let context = allowed.iter().map(|&i| values[i]).sum::<f64>() / allowed.len() as f64 + offsets[group_index];
            let groups = [
                vec![4u32],
                vec![5],
                if multi_label { vec![4, 5] } else { vec![6] },
            ];
            let scores = groups[..options[original].len()]
                .iter()
                .map(|group| {
                    context
                        * group
                            .iter()
                            .map(|&id| {
                                if id % 2 == 0 {
                                    f64::from(id + 1) / 16.0
                                } else {
                                    -f64::from(id + 1) / 16.0
                                }
                            })
                            .sum::<f64>()
                })
                .collect::<Vec<_>>();
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exponentials = scores
                .iter()
                .map(|v| (v - maximum).exp())
                .collect::<Vec<_>>();
            let sum = exponentials.iter().sum::<f64>();
            answer.push(exponentials.into_iter().map(|v| v / sum).collect());
        }
    }
    (answer, usage)
}
