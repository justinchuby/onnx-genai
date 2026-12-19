pub(super) const IMAGE_TEMPLATE: &str = "{% for part in messages[0].content %}{% if part.type == 'image' %}c<image>d{% else %}{{ part.text }}{% endif %}{% endfor %}";

impl Fixture {
    pub(super) fn qwen2vl_container(&self, sections: Option<&[u32]>) -> Vec<u8> {
        self.qwen2vl_container_with_template(sections, Some(IMAGE_TEMPLATE))
    }

    pub(super) fn qwen2vl_container_with_template(
        &self,
        sections: Option<&[u32]>,
        template: Option<&str>,
    ) -> Vec<u8> {
        let mut facts = self.bare_facts(64);
        facts.retain(|(name, _, _)| name != "tokenizer.chat_template");
        if let Some(template) = template {
            facts.push(("tokenizer.chat_template".into(), 8, wire::string(template)));
        }
        for (name, _, value) in &mut facts {
            if name == "general.architecture" {
                *value = wire::string("qwen2vl");
            } else if name == "tokenizer.huggingface.json" {
                let mut tokenizer: serde_json::Value = serde_json::from_slice(&value[8..]).unwrap();
                tokenizer["model"]["vocab"]["<image>"] = 7.into();
                let added = tokenizer["added_tokens"].as_array_mut().unwrap();
                for (id, content) in [(3, "c"), (4, "d"), (7, "<image>")] {
                    added.push(serde_json::json!({
                        "id": id, "content": content, "special": true, "single_word": false,
                        "lstrip": false, "rstrip": false, "normalized": false
                    }));
                }
                *value = wire::string(&tokenizer.to_string());
            } else if let Some(suffix) = name.strip_prefix("llama.") {
                *name = format!("qwen2vl.{suffix}");
            }
        }
        if let Some(sections) = sections {
            let mut value = 4u32.to_le_bytes().to_vec();
            value.extend((sections.len() as u64).to_le_bytes());
            value.extend(sections.iter().flat_map(|x| x.to_le_bytes()));
            facts.push(("qwen2vl.rope.dimension_sections".into(), 9, value));
        }
        wire::container(&facts, &self.wire)
    }
}

pub(super) fn windowed_projector(width: usize) -> Vec<u8> {
    windowed_projector_with_roles(width, false)
}

pub(super) fn windowed_combined_projector(width: usize) -> Vec<u8> {
    windowed_projector_with_roles(width, true)
}

fn windowed_projector_with_roles(width: usize, combined: bool) -> Vec<u8> {
    let mut f = Fixture::new(8, vec![]);
    f.wire.clear();
    f.weights.clear();
    let mut facts = vec![
        ("general.architecture".into(), 8, wire::string("clip")),
        (
            if combined { "clip.projector_type" } else { "clip.vision.projector_type" }.into(),
            8,
            wire::string(if combined { "qwen2.5o" } else { "qwen2.5vl_merger" }),
        ),
        ("clip.has_vision_encoder".into(), 7, vec![1]),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            6,
            1e-6f32.to_le_bytes().to_vec(),
        ),
    ];
    if combined {
        facts.push(("clip.has_audio_encoder".into(), 7, vec![1]));
    }
    for (field, value) in [
        ("image_size", 8),
        ("patch_size", 2),
        ("embedding_length", 8),
        ("feed_forward_length", 16),
        ("projection_dim", width),
        ("attention.head_count", 2),
        ("block_count", 1),
        ("spatial_merge_size", 2),
        ("n_wa_pattern", 2),
        ("window_size", 8),
        ("image_min_pixels", 32),
    ] {
        facts.push((
            format!("clip.vision.{field}"),
            4,
            (value as u32).to_le_bytes().to_vec(),
        ));
    }
    for (key, shape, norm) in [
        ("v.patch_embd.weight", &[8, 3, 2, 2][..], false),
        ("v.patch_embd.weight.1", &[8, 3, 2, 2][..], false),
        ("v.blk.0.ln1.weight", &[8][..], true),
        ("v.blk.0.ln2.weight", &[8][..], true),
        ("v.blk.0.attn_qkv.weight", &[24, 8][..], false),
        ("v.blk.0.attn_out.weight", &[8, 8][..], false),
        ("v.blk.0.ffn_gate.weight", &[16, 8][..], false),
        ("v.blk.0.ffn_up.weight", &[16, 8][..], false),
        ("v.blk.0.ffn_down.weight", &[8, 16][..], false),
        ("mm.input_norm.weight", &[8][..], true),
        ("mm.0.weight", &[32, 32][..], false),
        ("mm.2.weight", &[width, 32][..], false),
    ] {
        f.add(key.into(), shape, norm);
    }
    wire::container(&facts, &f.wire)
}
