	.build_version macos, 11, 0
	.section	__TEXT,__text,regular,pure_instructions
	.globl	_nxrt_ordered_four_probe
	.p2align	2
_nxrt_ordered_four_probe:
	.cfi_startproc
	stp	x29, x30, [sp, #-16]!
	.cfi_def_cfa_offset 16
	mov	x29, sp
	.cfi_def_cfa w29, 16
	.cfi_offset w30, -8
	.cfi_offset w29, -16
	.cfi_remember_state
	cmp	x4, x1
	b.hi	LBB0_18
	mov	x9, x2
	ldr	x2, [x2, #8]
	adds	x1, x4, x3
	b.hs	LBB0_17
	cmp	x1, x2
	b.hi	LBB0_17
	ldr	x2, [x9, #24]
	cmp	x1, x2
	b.hi	LBB0_17
	ldr	x2, [x9, #40]
	cmp	x1, x2
	b.hi	LBB0_17
	ldr	x2, [x9, #56]
	cmp	x1, x2
	b.hi	LBB0_17
	cbz	x4, LBB0_16
	ldr	x13, [x9]
	ldr	x12, [x9, #16]
	ldr	x11, [x9, #32]
	ldr	x10, [x9, #48]
	lsl	x14, x4, #2
	ldp	s0, s1, [x5]
	ldp	s2, s3, [x5, #8]
	sub	x9, x14, #4
	lsr	x9, x9, #2
	sub	x15, x4, #1
	cmp	x9, x15
	csel	x9, x9, x15, lo
	cmp	x9, #16
	b.hs	LBB0_9
	mov	x15, #0
	mov	x9, x0
	b	LBB0_11
LBB0_9:
	add	x9, x9, #1
	ands	x15, x9, #0xf
	mov	w16, #16
	csel	x15, x16, x15, eq
	sub	x15, x9, x15
	add	x9, x0, x15, lsl #2
	lsl	x16, x3, #2
	add	x6, x16, #32
	add	x16, x13, x6
	add	x17, x12, x6
	add	x1, x11, x6
	add	x2, x0, #32
	add	x6, x10, x6
	mov	x7, x15
LBB0_10:
	ldp	q16, q4, [x2, #-32]
	ldp	q5, q6, [x2]
	ldp	q7, q17, [x16, #-32]
	ldp	q18, q25, [x16]
	fmul.4s	v24, v16, v7
	fmul.4s	v23, v4, v17
	fmul.4s	v21, v5, v18
	ldp	q7, q17, [x17, #-32]
	ldp	q18, q26, [x17]
	fmul.4s	v22, v16, v7
	fmul.4s	v20, v4, v17
	fmul.4s	v18, v5, v18
	ldp	q7, q17, [x1, #-32]
	ldp	q27, q28, [x1]
	fmul.4s	v19, v16, v7
	fmul.4s	v17, v4, v17
	fmul.4s	v7, v5, v27
	ldp	q27, q29, [x6, #-32]
	fmul.4s	v16, v16, v27
	fmul.4s	v4, v4, v29
	ldp	q27, q29, [x6]
	fmul.4s	v5, v5, v27
	fmul.4s	v27, v6, v25
	fmul.4s	v26, v6, v26
	fmul.4s	v25, v6, v28
	fmul.4s	v6, v6, v29
	mov	s28, v24[1]
	fadd	s0, s0, s24
	fadd	s0, s0, s28
	mov	s28, v24[2]
	fadd	s0, s0, s28
	mov	s24, v24[3]
	fadd	s0, s0, s24
	mov	s24, v23[1]
	fadd	s0, s0, s23
	fadd	s0, s0, s24
	mov	s24, v23[2]
	fadd	s0, s0, s24
	mov	s23, v23[3]
	fadd	s0, s0, s23
	mov	s23, v21[1]
	fadd	s0, s0, s21
	fadd	s0, s0, s23
	mov	s23, v21[2]
	fadd	s0, s0, s23
	mov	s21, v21[3]
	fadd	s0, s0, s21
	mov	s21, v27[1]
	fadd	s0, s0, s27
	fadd	s0, s0, s21
	mov	s21, v27[2]
	fadd	s0, s0, s21
	mov	s21, v27[3]
	fadd	s0, s0, s21
	mov	s21, v22[1]
	fadd	s1, s1, s22
	fadd	s1, s1, s21
	mov	s21, v22[2]
	fadd	s1, s1, s21
	mov	s21, v22[3]
	fadd	s1, s1, s21
	mov	s21, v20[1]
	fadd	s1, s1, s20
	fadd	s1, s1, s21
	mov	s21, v20[2]
	fadd	s1, s1, s21
	mov	s20, v20[3]
	fadd	s1, s1, s20
	mov	s20, v18[1]
	fadd	s1, s1, s18
	fadd	s1, s1, s20
	mov	s20, v18[2]
	fadd	s1, s1, s20
	mov	s18, v18[3]
	fadd	s1, s1, s18
	mov	s18, v26[1]
	fadd	s1, s1, s26
	fadd	s1, s1, s18
	mov	s18, v26[2]
	fadd	s1, s1, s18
	mov	s18, v26[3]
	fadd	s1, s1, s18
	mov	s18, v19[1]
	fadd	s2, s2, s19
	fadd	s2, s2, s18
	mov	s18, v19[2]
	fadd	s2, s2, s18
	mov	s18, v19[3]
	fadd	s2, s2, s18
	mov	s18, v17[1]
	fadd	s2, s2, s17
	fadd	s2, s2, s18
	mov	s18, v17[2]
	fadd	s2, s2, s18
	mov	s17, v17[3]
	fadd	s2, s2, s17
	mov	s17, v7[1]
	fadd	s2, s2, s7
	fadd	s2, s2, s17
	mov	s17, v7[2]
	fadd	s2, s2, s17
	mov	s7, v7[3]
	fadd	s2, s2, s7
	mov	s7, v25[1]
	fadd	s2, s2, s25
	fadd	s2, s2, s7
	mov	s7, v25[2]
	fadd	s2, s2, s7
	mov	s7, v25[3]
	fadd	s2, s2, s7
	mov	s7, v16[1]
	fadd	s3, s3, s16
	fadd	s3, s3, s7
	mov	s7, v16[2]
	fadd	s3, s3, s7
	mov	s7, v16[3]
	fadd	s3, s3, s7
	mov	s7, v4[1]
	fadd	s3, s3, s4
	fadd	s3, s3, s7
	mov	s7, v4[2]
	fadd	s3, s3, s7
	mov	s4, v4[3]
	fadd	s3, s3, s4
	mov	s4, v5[1]
	fadd	s3, s3, s5
	fadd	s3, s3, s4
	mov	s4, v5[2]
	fadd	s3, s3, s4
	mov	s4, v5[3]
	fadd	s3, s3, s4
	mov	s4, v6[1]
	fadd	s3, s3, s6
	fadd	s3, s3, s4
	mov	s4, v6[2]
	fadd	s3, s3, s4
	mov	s4, v6[3]
	fadd	s3, s3, s4
	add	x16, x16, #64
	add	x17, x17, #64
	add	x1, x1, #64
	add	x2, x2, #64
	add	x6, x6, #64
	subs	x7, x7, #16
	b.ne	LBB0_10
LBB0_11:
	mov	x16, #0
	add	x14, x0, x14
	sub	x17, x4, x15
	lsl	x15, x15, #2
	add	x15, x15, x3, lsl #2
	add	x13, x13, x15
	add	x12, x12, x15
	add	x11, x11, x15
	add	x10, x10, x15
LBB0_12:
	add	x15, x9, x16
	ldr	s4, [x15], #4
	ldr	s5, [x13, x16]
	fmul	s5, s4, s5
	ldr	s6, [x12, x16]
	fadd	s0, s0, s5
	fmul	s5, s4, s6
	fadd	s1, s1, s5
	ldr	s5, [x11, x16]
	fmul	s5, s4, s5
	fadd	s2, s2, s5
	ldr	s5, [x10, x16]
	fmul	s4, s4, s5
	fadd	s3, s3, s4
	cmp	x15, x14
	b.eq	LBB0_15
	add	x16, x16, #4
	subs	x17, x17, #1
	b.ne	LBB0_12
Lloh0:
	adrp	x2, l_anon.158dd7e5669261543dad3ad24d4d40af.3@PAGE
Lloh1:
	add	x2, x2, l_anon.158dd7e5669261543dad3ad24d4d40af.3@PAGEOFF
	mov	x0, x4
	mov	x1, x4
	bl	__RNvNtCslWxY2MhVcag_4core9panicking18panic_bounds_check
LBB0_15:
	stp	s0, s1, [x5]
	stp	s2, s3, [x5, #8]
LBB0_16:
	ldr	q0, [x5]
	str	q0, [x8]
	.cfi_def_cfa wsp, 16
	ldp	x29, x30, [sp], #16
	.cfi_def_cfa_offset 0
	.cfi_restore w30
	.cfi_restore w29
	ret
LBB0_17:
	.cfi_restore_state
Lloh2:
	adrp	x8, l_anon.158dd7e5669261543dad3ad24d4d40af.1@PAGE
Lloh3:
	add	x8, x8, l_anon.158dd7e5669261543dad3ad24d4d40af.1@PAGEOFF
	mov	x0, x3
	mov	x3, x8
	bl	__RNvNtNtCslWxY2MhVcag_4core5slice5index16slice_index_fail
LBB0_18:
	mov	x2, x1
Lloh4:
	adrp	x3, l_anon.158dd7e5669261543dad3ad24d4d40af.4@PAGE
Lloh5:
	add	x3, x3, l_anon.158dd7e5669261543dad3ad24d4d40af.4@PAGEOFF
	mov	x0, #0
	mov	x1, x4
	bl	__RNvNtNtCslWxY2MhVcag_4core5slice5index16slice_index_fail
	.loh AdrpAdd	Lloh0, Lloh1
	.loh AdrpAdd	Lloh2, Lloh3
	.loh AdrpAdd	Lloh4, Lloh5
	.cfi_endproc

	.section	__TEXT,__cstring,cstring_literals
l_anon.158dd7e5669261543dad3ad24d4d40af.0:
	.asciz	"/tmp/nxrt-dot4-codegen-probe.rs"

	.section	__DATA,__const
	.p2align	3, 0x0
l_anon.158dd7e5669261543dad3ad24d4d40af.1:
	.quad	l_anon.158dd7e5669261543dad3ad24d4d40af.0
	.asciz	"\037\000\000\000\000\000\000\000\t\000\000\000'\000\000"

	.section	__TEXT,__cstring,cstring_literals
l_anon.158dd7e5669261543dad3ad24d4d40af.2:
	.asciz	"/tmp/nxrt-control-flow-weight-sharing/crates/onnx-runtime-ep-cpu/src/kernels/ordered_dot.rs"

	.section	__DATA,__const
	.p2align	3, 0x0
l_anon.158dd7e5669261543dad3ad24d4d40af.3:
	.quad	l_anon.158dd7e5669261543dad3ad24d4d40af.2
	.asciz	"[\000\000\000\000\000\000\000\020\000\000\000\024\000\000"

	.p2align	3, 0x0
l_anon.158dd7e5669261543dad3ad24d4d40af.4:
	.quad	l_anon.158dd7e5669261543dad3ad24d4d40af.0
	.asciz	"\037\000\000\000\000\000\000\000\b\000\000\000\033\000\000"

.subsections_via_symbols
