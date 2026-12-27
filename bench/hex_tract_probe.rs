//! Numeric parity probe for the pinned Hex macOS models. Copy to the
//! checkout's examples/ directory, build in release both with and without
//! the hex_tract.py overlay, then run both in the same directory with the
//! verified det.onnx, rec.onnx and camp.onnx files. Compare stdout byte for
//! byte and check that the output shapes printed on stderr match.
use std::io::{self, Write};
use tract_onnx::prelude::*;

fn main() -> TractResult<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (model, dims) in [
        ("det.onnx", vec![1, 3, 96, 128]),
        ("rec.onnx", vec![1, 3, 48, 160]),
        ("rec.onnx", vec![1, 3, 48, 320]),
        ("camp.onnx", vec![1, 200, 80]),
    ] {
        let engine = tract_onnx::onnx()
            .with_ignore_value_info(model != "camp.onnx")
            .with_ignore_output_shapes(true);
        let plan = engine
            .model_for_path(model)?
            .with_input_fact(0, f32::fact(dims.as_slice()).into())?
            .into_optimized()?
            .into_runnable()?;
        let n = dims.iter().product::<usize>();
        let data: Vec<_> = (0..n)
            .map(|i| ((i * 73 % 257) as f32 - 128.0) / 128.0)
            .collect();
        let input = Tensor::from_shape(&dims, &data)?;
        let outputs = plan.run(tvec!(input.into()))?;
        for tensor in outputs {
            let a = tensor.to_plain_array_view::<f32>()?;
            eprintln!("{model} {dims:?} => {:?}", a.shape());
            assert!(!a.is_empty() && a.iter().all(|f| f.is_finite()));
            for &f in a.iter() {
                out.write_all(&f.to_le_bytes())?;
            }
        }
    }
    out.flush()?;
    Ok(())
}
