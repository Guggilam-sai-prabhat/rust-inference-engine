use safetensors::tensor::{serialize, Dtype, TensorView};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

pub const INDEX: &str = "model.safetensors.index.json";
pub const FIRST: &str = "model-00001-of-00002.safetensors";
pub const SECOND: &str = "model-00002-of-00002.safetensors";

pub struct Tensor {
    pub external: String,
    pub internal: String,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    pub bytes: Vec<u8>,
}

pub struct Fixture {
    pub config: Value,
    pub tensors: Vec<Tensor>,
}

impl Fixture {
    pub fn new(dhir: bool) -> Self {
        let config = json!({
            "architectures": [if dhir { "DhirForCausalLM" } else { "LlamaForCausalLM" }],
            "model_type": if dhir { "dhir" } else { "llama" },
            "hidden_size": 4, "intermediate_size": 6, "vocab_size": 8,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 2,
            "num_hidden_layers": 1, "max_position_embeddings": 32,
            "hidden_act": "silu", "rope_theta": 1000000.0, "rms_norm_eps": 0.000001,
            "tie_word_embeddings": true,
        });
        let mut tensors = Vec::new();
        let mut add = |external: &str, internal: &str, shape: &[usize]| {
            let variant = tensors.len();
            let (dtype, item) = match variant % 3 {
                0 => (Dtype::BF16, [variant as u8, 0x3f].to_vec()),
                1 => (Dtype::F32, [variant as u8, 0, 0, 0x80].to_vec()),
                _ => (Dtype::F16, [variant as u8, 0x3c].to_vec()),
            };
            let bytes = item.repeat(shape.iter().product());
            tensors.push(Tensor {
                external: external.into(),
                internal: internal.into(),
                shape: shape.to_vec(),
                dtype,
                bytes,
            });
        };
        add(
            "model.embed_tokens.weight",
            "token_embedding.weight",
            &[8, 4],
        );
        add("model.norm.weight", "output_norm.weight", &[4]);
        add(
            "model.layers.0.input_layernorm.weight",
            "layers.0.attention_norm.weight",
            &[4],
        );
        add(
            "model.layers.0.post_attention_layernorm.weight",
            "layers.0.ffn_norm.weight",
            &[4],
        );
        add(
            "model.layers.0.self_attn.q_proj.weight",
            "layers.0.attention.query.weight",
            &[4, 4],
        );
        add(
            "model.layers.0.self_attn.k_proj.weight",
            "layers.0.attention.key.weight",
            &[2, 4],
        );
        add(
            "model.layers.0.self_attn.v_proj.weight",
            "layers.0.attention.value.weight",
            &[2, 4],
        );
        add(
            "model.layers.0.self_attn.o_proj.weight",
            "layers.0.attention.output.weight",
            &[4, 4],
        );
        add(
            "model.layers.0.mlp.gate_proj.weight",
            "layers.0.ffn.gate.weight",
            &[6, 4],
        );
        add(
            "model.layers.0.mlp.up_proj.weight",
            "layers.0.ffn.up.weight",
            &[6, 4],
        );
        add(
            "model.layers.0.mlp.down_proj.weight",
            "layers.0.ffn.down.weight",
            &[4, 6],
        );
        if dhir {
            add(
                "model.layers.0.self_attn.q_norm.weight",
                "layers.0.attention.query_norm.weight",
                &[2],
            );
            add(
                "model.layers.0.self_attn.k_norm.weight",
                "layers.0.attention.key_norm.weight",
                &[2],
            );
        }
        Self { config, tensors }
    }

    pub fn write(&self, dir: &Path, shards: bool) -> Result<(), Box<dyn std::error::Error>> {
        fs::write(dir.join("config.json"), serde_json::to_vec(&self.config)?)?;
        fs::write(
            dir.join("tokenizer.json"),
            br#"{"model":{"type":"WordLevel","vocab":{"x":0}}}"#,
        )?;
        fs::write(
            dir.join("tokenizer_config.json"),
            br#"{"model_max_length":32}"#,
        )?;
        fs::write(dir.join("generation_config.json"), br#"{"eos_token_id":1}"#)?;
        fs::write(
            dir.join("chat_template.jinja"),
            b"{{ messages[0]['content'] }}",
        )?;
        if shards {
            let (first, second) = self.tensors.split_at(self.tensors.len() / 2);
            write_shard(dir, FIRST, first)?;
            write_shard(dir, SECOND, second)?;
            let map: BTreeMap<_, _> = first
                .iter()
                .map(|tensor| (&tensor.external, FIRST))
                .chain(second.iter().map(|tensor| (&tensor.external, SECOND)))
                .collect();
            let total_size: usize = self.tensors.iter().map(|tensor| tensor.bytes.len()).sum();
            fs::write(
                dir.join(INDEX),
                serde_json::to_vec(&json!({
                    "metadata":{"total_size":total_size}, "weight_map":map
                }))?,
            )?;
        } else {
            write_shard(dir, "model.safetensors", &self.tensors)?;
        }
        Ok(())
    }
}

pub fn write_shard(
    dir: &Path,
    name: &str,
    tensors: &[Tensor],
) -> Result<(), Box<dyn std::error::Error>> {
    let views = tensors
        .iter()
        .map(|tensor| {
            Ok((
                tensor.external.as_str(),
                TensorView::new(tensor.dtype, tensor.shape.clone(), &tensor.bytes)?,
            ))
        })
        .collect::<Result<Vec<_>, safetensors::SafeTensorError>>()?;
    fs::write(
        dir.join(name),
        serialize(views, Some(HashMap::from([("format".into(), "pt".into())])))?,
    )?;
    Ok(())
}
