//! Drift bindings for the canonical GGUF importance-quantization grids.
use std::sync::OnceLock;

use onnx_runtime_ep_api::Result;
use onnx_runtime_ir::dequantize_packed::Format;
use onnx_runtime_quantization::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XS_SIGNS, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
};

use super::{half, read};
use crate::region::builder::{Builder, Value};

// Offsets are INT32 words in the same order as bind() constructs the buffer.
const IQ1: usize = 0;
const IQ2XXS: usize = IQ1 + 2 * IQ1S_GRID.len();
const IQ2XS: usize = IQ2XXS + 2 * IQ2XXS_GRID.len();
const IQ2S: usize = IQ2XS + 2 * IQ2XS_GRID.len();
const IQ3XXS: usize = IQ2S + 2 * IQ2S_GRID.len();
const IQ3S: usize = IQ3XXS + IQ3XXS_GRID.len();
const SIGNS: usize = IQ3S + IQ3S_GRID.len();

pub(crate) fn needs_grid(format: Format) -> bool {
    matches!(
        format,
        Format::Iq1S
            | Format::Iq1M
            | Format::Iq2Xxs
            | Format::Iq2Xs
            | Format::Iq2S
            | Format::Iq3Xxs
            | Format::Iq3S
    )
}

pub(crate) fn bind(builder: &mut Builder<'_>) -> Result<Value> {
    static WORDS: OnceLock<Vec<i32>> = OnceLock::new();
    let words = WORDS.get_or_init(|| {
        IQ1S_GRID
            .iter()
            .chain(&IQ2XXS_GRID)
            .chain(&IQ2XS_GRID)
            .chain(&IQ2S_GRID)
            .flat_map(|&value| [value as i32, (value >> 32) as i32])
            .chain(
                IQ3XXS_GRID
                    .iter()
                    .chain(&IQ3S_GRID)
                    .map(|&value| value as i32),
            )
            .chain(IQ2XS_SIGNS.iter().map(|&value| i32::from(value)))
            .collect()
    });
    builder.word_constant([1, 1, 1, words.len() as i32], words)
}

fn read_word(code: &mut String, name: &str, offset: &str, bytes: usize) {
    use std::fmt::Write;
    for byte in 0..bytes {
        read(
            code,
            &format!("{name}_{byte}"),
            &format!("({offset}) + {byte}"),
        );
    }
    write!(code, "    uint {name} = {name}_0").unwrap();
    for byte in 1..bytes {
        write!(code, " | ({name}_{byte} << {}u)", byte * 8).unwrap();
    }
    code.push_str(";\n");
}

pub(super) fn decode(code: &mut String, format: i32) {
    use std::fmt::Write;
    code.push_str("    int group = i / 32; int vector = (i / 8) % 4; int component = i % 8;\n");
    if format != 29 {
        half(code, "delta", 0);
    }
    let (grid, words) = match format {
        16 | 18 => {
            let offset = if format == 16 {
                "6 + group * 8"
            } else {
                "66 + group * 4"
            };
            read_word(code, "meta", offset, 4);
            writeln!(code, "    int sign_word = {SIGNS} + ucl::Convert<int>((meta >> ucl::Convert<uint>(7 * vector)) & 127u);").unwrap();
            code.push_str("    uint signs = ucl::Convert<uint>(args.iq_table.Read(0, 0, sign_word / 4)[sign_word % 4]);\n");
            if format == 16 {
                read(code, "grid_index", "2 + group * 8 + vector");
                code.push_str("    float scale = delta * (0.5f + ucl::Convert<float>(meta >> 28u)) * 0.25f;\n");
                (IQ2XXS, 2)
            } else {
                read(code, "grid_index", "2 + i / 4");
                code.push_str(
                    "    float scale = delta * (0.5f + ucl::Convert<float>(meta >> 28u)) * 0.5f;\n",
                );
                (IQ3XXS, 1)
            }
        }
        17 | 22 => {
            read(
                code,
                "scales",
                if format == 17 {
                    "66 + group"
                } else {
                    "74 + group"
                },
            );
            code.push_str("    float scale = delta * (0.5f + ucl::Convert<float>((scales >> ucl::Convert<uint>(4 * (vector / 2))) & 15u)) * 0.25f;\n");
            if format == 17 {
                read_word(code, "quant", "2 + 2 * (i / 8)", 2);
                writeln!(code, "    uint grid_index = quant & 511u; int sign_word = {SIGNS} + ucl::Convert<int>(quant >> 9u);").unwrap();
                code.push_str("    uint signs = ucl::Convert<uint>(args.iq_table.Read(0, 0, sign_word / 4)[sign_word % 4]);\n");
                (IQ2XS, 2)
            } else {
                read(code, "low", "2 + i / 8");
                read(code, "high", "66 + group");
                read(code, "signs", "34 + i / 8");
                code.push_str("    uint grid_index = low | (((high >> ucl::Convert<uint>(2 * vector)) & 3u) << 8u);\n");
                (IQ2S, 2)
            }
        }
        21 => {
            read(code, "low", "2 + i / 4");
            read(code, "high", "66 + group");
            read(code, "signs", "74 + i / 8");
            read(code, "scales", "106 + i / 64");
            code.push_str(r#"
    uint grid_index = low | (((high >> ucl::Convert<uint>((i / 4) % 8)) & 1u) << 8u);
    float scale = delta * ucl::Convert<float>(1u + 2u * ((scales >> ucl::Convert<uint>(4 * (group % 2))) & 15u));
"#);
            (IQ3S, 1)
        }
        19 | 29 => {
            if format == 19 {
                read(code, "low", "2 + i / 8");
                read_word(code, "high", "34 + group * 2", 2);
                code.push_str(
                    r#"
    uint grid_index = low | (((high >> ucl::Convert<uint>(3 * vector)) & 7u) << 8u);
    float scale = delta * ucl::Convert<float>(2u * ((high >> 12u) & 7u) + 1u);
    float bias = (high & 32768u) == 0u ? 0.125f : -0.125f;
"#,
                );
            } else {
                read(code, "low", "i / 8");
                read(code, "high", "32 + i / 16");
                for word in 0..4 {
                    read_word(code, &format!("s{word}"), &(48 + 2 * word).to_string(), 2);
                }
                read_word(code, "local", "48 + 2 * (i / 64)", 2);
                code.push_str(
                    r#"
    uint delta_bits = (s0 >> 12u) | ((s1 >> 8u) & 240u) | ((s2 >> 4u) & 3840u) | (s3 & 61440u);
    uint nibble = high >> ucl::Convert<uint>(4 * (vector % 2));
    uint grid_index = low | ((nibble & 7u) << 8u);
    float bias = (nibble & 8u) == 0u ? 0.125f : -0.125f;
"#,
                );
                code.push_str("    float delta = 0.0f;\n");
                code.push_str(
                    &super::HALF
                        .replace("BITS", "delta_bits")
                        .replace("VALUE", "delta"),
                );
                code.push_str("    float scale = delta * ucl::Convert<float>(2u * ((local >> ucl::Convert<uint>(6 * (group % 2) + 3 * (vector / 2))) & 7u) + 1u);\n");
            }
            (IQ1, 2)
        }
        _ => unreachable!("IQ grid decoder only accepts IQ1, IQ2, and IQ3 formats"),
    };
    writeln!(
        code,
        "    int word = {grid} + {words} * ucl::Convert<int>(grid_index) + component / 4 * {};",
        words - 1
    )
    .unwrap();
    code.push_str(
        r#"
    uint packed_word = ucl::Reinterpret<int, uint>(args.iq_table.Read(0, 0, word / 4)[word % 4]);
    uint magnitude = (packed_word >> ucl::Convert<uint>(8 * (component % 4))) & 255u;
"#,
    );
    if matches!(format, 19 | 29) {
        code.push_str("    result[lane] = scale * (ucl::Convert<float>(ucl::Convert<int>(magnitude ^ 128u) - 128) + bias);\n");
    } else {
        code.push_str("    float value = scale * ucl::Convert<float>(magnitude); result[lane] = ((signs >> ucl::Convert<uint>(component)) & 1u) == 0u ? value : -value;\n");
    }
}
