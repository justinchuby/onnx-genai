//! ORT owns the input, exercising its actual null empty-storage representation.
use super::*;

#[derive(Clone, Copy)]
enum Case {
    Input,
    Output,
    Both,
}

impl Case {
    fn name(self) -> &'static str {
        match self {
            Self::Input => "empty_input_concat",
            Self::Output => "empty_output_slice",
            Self::Both => "empty_input_output_add",
        }
    }
    fn op(self) -> &'static str {
        match self {
            Self::Input => "Concat",
            Self::Output => "Slice",
            Self::Both => "Add",
        }
    }
    fn input_shape(self) -> [i64; 2] {
        match self {
            Self::Output => [2, 2],
            _ => [0, 2],
        }
    }
    fn output_shape(self) -> [i64; 2] {
        match self {
            Self::Input => [1, 2],
            _ => [0, 2],
        }
    }
    fn model(self) -> String {
        let input = textproto_tensor_type(ELEM_F32, &self.input_shape());
        let output = textproto_tensor_type(ELEM_F32, &self.output_shape());
        let body = match self {
            Self::Input => {
                r#"
                initializer { name: "B" data_type: 1 dims: 1 dims: 2 float_data: 3 float_data: 5 }
                node { op_type: "Concat" input: "X" input: "B" output: "Y"
                       attribute { name: "axis" type: INT i: 0 } }
            "#
            }
            Self::Output => {
                r#"
                initializer { name: "starts" data_type: 7 dims: 1 int64_data: 0 }
                initializer { name: "ends" data_type: 7 dims: 1 int64_data: 0 }
                initializer { name: "axes" data_type: 7 dims: 1 int64_data: 0 }
                node { op_type: "Slice" input: "X" input: "starts" input: "ends" input: "axes" output: "Y" }
            "#
            }
            Self::Both => {
                r#"
                initializer { name: "B" data_type: 1 dims: 1 float_data: 1 }
                node { op_type: "Add" input: "X" input: "B" output: "Y" }
            "#
            }
        };
        format!(
            r#"ir_version: 10 opset_import {{ domain: "" version: 17 }}
            graph {{ name: "{}" input {{ name: "X" {input} }} output {{ name: "Y" {output} }} {body} }}"#,
            self.name()
        )
    }
}

unsafe fn run_case(api: *const ort::OrtApi, session: *mut ort::OrtSession, case: Case) {
    unsafe {
        let mut allocator = ptr::null_mut();
        check_status(
            api,
            ((*api).GetAllocatorWithDefaultOptions.unwrap())(&mut allocator),
            "default allocator",
        );
        let dims = case.input_shape();
        let mut input = ptr::null_mut();
        check_status(
            api,
            ((*api).CreateTensorAsOrtValue.unwrap())(
                allocator,
                dims.as_ptr(),
                dims.len(),
                ELEM_F32,
                &mut input,
            ),
            "allocate ORT-owned input",
        );
        assert!(
            !input.is_null(),
            "a present zero-sized tensor still has an OrtValue"
        );
        let mut input_data = ptr::null_mut();
        check_status(
            api,
            ((*api).GetTensorMutableData.unwrap())(input, &mut input_data),
            "read ORT-owned input storage",
        );
        if dims[0] == 0 {
            assert!(
                input_data.is_null(),
                "this witness must exercise ORT's actual null empty storage"
            );
        } else {
            assert!(!input_data.is_null());
            ptr::copy_nonoverlapping([3f32, 5., 7., 11.].as_ptr(), input_data.cast::<f32>(), 4);
        }
        let x = CString::new("X").unwrap();
        let y = CString::new("Y").unwrap();
        for _ in 0..3 {
            let mut output = ptr::null_mut();
            check_status(
                api,
                ((*api).Run.unwrap())(
                    session,
                    ptr::null(),
                    [x.as_ptr()].as_ptr(),
                    [input.cast_const()].as_ptr(),
                    1,
                    [y.as_ptr()].as_ptr(),
                    1,
                    &mut output,
                ),
                "run present empty tensor",
            );
            assert!(!output.is_null(), "empty output is present");
            let mut info = ptr::null_mut();
            check_status(
                api,
                ((*api).GetTensorTypeAndShape.unwrap())(output, &mut info),
                "output type/shape",
            );
            let mut rank = 0;
            check_status(
                api,
                ((*api).GetDimensionsCount.unwrap())(info, &mut rank),
                "output rank",
            );
            assert_eq!(rank, 2);
            let mut shape = [0i64; 2];
            check_status(
                api,
                ((*api).GetDimensions.unwrap())(info, shape.as_mut_ptr(), 2),
                "output dimensions",
            );
            assert_eq!(shape, case.output_shape());
            let mut count = usize::MAX;
            check_status(
                api,
                ((*api).GetTensorShapeElementCount.unwrap())(info, &mut count),
                "output element count",
            );
            let expected = match case {
                Case::Input => &[3f32, 5.][..],
                _ => &[],
            };
            assert_eq!(count, expected.len());
            let mut data = ptr::null_mut();
            check_status(
                api,
                ((*api).GetTensorMutableData.unwrap())(output, &mut data),
                "output storage",
            );
            if expected.is_empty() {
                assert!(
                    data.is_null(),
                    "ORT-owned empty output should exercise null storage too"
                );
            } else {
                assert!(!data.is_null());
                assert_eq!(
                    std::slice::from_raw_parts(data.cast::<f32>(), count),
                    expected
                );
            }
            ((*api).ReleaseTensorTypeAndShapeInfo.unwrap())(info);
            ((*api).ReleaseValue.unwrap())(output);
        }
        ((*api).ReleaseValue.unwrap())(input);
    }
}

fn check(case: Case) {
    let _lock = lock_ort_ep();
    let path = write_generated_model(case.name(), &case.model());
    let reg = format!("cpu_ep_{}", case.name());
    let Some((_lib, api, env, options, session)) =
        (unsafe { conformance_setup(&reg, &path, true) })
    else {
        eprintln!(
            "*** SKIPPED: {} — ORT or EP cdylib not found ***",
            case.name()
        );
        return;
    };
    unsafe {
        let assignment = query_ep_assignment(api, session);
        assert_eq!(assignment.ops_on_our_ep(), [case.op()]);
        assert!(assignment.ops_not_on_our_ep().is_empty());
        run_case(api, session, case);
        let (baseline_options, baseline_session) = try_plain_ort_session(api, env, &path).unwrap();
        run_case(api, baseline_session, case);
        ((*api).ReleaseSession.unwrap())(baseline_session);
        ((*api).ReleaseSessionOptions.unwrap())(baseline_options);
        conformance_teardown_with_custom_domain(api, env, options, session, &reg, ptr::null_mut());
        eprintln!(
            "[{}] own EP with fallback disabled and ORT baseline passed",
            case.name()
        );
    }
}

#[test]
fn ort_allocated_empty_input_remains_present() {
    check(Case::Input);
}
#[test]
fn ort_allocated_empty_output_remains_present() {
    check(Case::Output);
}
#[test]
fn ort_allocated_empty_input_and_output_remain_present() {
    check(Case::Both);
}
