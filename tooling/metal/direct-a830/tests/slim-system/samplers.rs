// SPDX-License-Identifier: MIT
// Child of the staged engine_pointer_cells test: a shader's own samplers in tables and choices (samplers.metal) through
// the production AIR translation and the SPIR-V interpreter. Each descriptor of a texture and a sampler is bound to one
// texel that names the two, so a sample's value says which the shader chose.
use super::*;
use crate::pipeline::sym::SamplerRef;
use crate::spirv::interp::{run_with_images, Image};

const SOFT: u32 = 1;
const HARD: u32 = 2;
const TILED: u32 = 3;
/// The argument `[[sampler(0)]]`.
const BOUND: u32 = 4;
/// What the texture at `[[texture(1)]]` adds.
const OTHER: u32 = 10;
const PICKS: [u32; 3] = [SOFT, HARD, TILED];
const MODES: [(u32, u32); 3] = [(TILED, 1), (SOFT, 2), (HARD, 3)];
const PAIRS: [[(u32, u32); 2]; 2] = [[(SOFT, 1), (HARD, 2)], [(TILED, 3), (SOFT, 4)]];

fn air() -> Vec<u8> {
    let at = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tests/slim_system/samplers.air");
    std::fs::read(&at).unwrap_or_else(|e| panic!("samplers.air: {e}"))
}

/// The descriptors of a texture and a sampler that `name` declares.
fn pairs(bc: &[u8], name: &str, stem: &str) -> Vec<(ResourceSlot, SamplerRef)> {
    let a = compile(bc, name, &p(stem)).unwrap_or_else(|e| panic!("{name} {stem}: {e}"));
    link_and_validate(&a, &p(stem)).unwrap_or_else(|e| panic!("{name} {stem}: {e}"));
    let of = |slot: ResourceSlot| match slot.kind {
        ResourceKind::CombinedTextureSampler(c) => Some((slot, c.sampler)),
        _ => None,
    };
    a.interface.descriptors.iter().filter_map(|d| of(d.slot)).collect()
}

/// The state words of the three samplers, from the kernels that use one each.
fn states(bc: &[u8]) -> Vec<(SamplerRef, u32)> {
    [("only_soft", SOFT), ("only_hard", HARD), ("only_tiled", TILED)]
        .map(|(name, id)| match pairs(bc, name, PROFILES[0])[..] {
            [(_, sampler @ SamplerRef::Constexpr(_))] => (sampler, id),
            ref other => panic!("{name}: {other:?}"),
        })
        .into()
}

/// What `name` writes for `input`, the same on every profile and in both orders of its threads. A read past the end of
/// the constants gives zero, as the robust buffers of all these devices do.
fn answer(name: &str, input: &[u32]) -> Vec<f32> {
    let bc = air();
    let states = states(&bc);
    let id = |s: SamplerRef| states.iter().find(|(of, _)| *of == s).map_or(BOUND, |&(_, id)| id);
    let mut first: Option<Vec<f32>> = None;
    for stem in PROFILES {
        let images: Vec<Image> = pairs(&bc, name, stem)
            .iter()
            .map(|&(slot, sampler)| {
                let value = (id(sampler) + slot.index * OTHER) as f32;
                Image { texels: vec![[value.to_bits(); 4]], ..Image::new(slot, [1; 3], 1, 1, 1) }
            })
            .collect();
        let (plan, m) = typed_module(&bc, name, &p(stem)).expect("module");
        let mut bound = resources(&plan, &[vec![0; THREADS as usize], input.to_vec()]);
        let constants = ResourceKind::Synthetic(SyntheticBinding::ConstantBlob);
        for blob in bound.buffers.iter_mut().filter(|b| b.slot.is_some_and(|s| s.kind == constants)) {
            blob.bytes.resize(blob.bytes.len() + 8 * THREADS as usize, 0);
        }
        for order in [Order::Forward, Order::Reverse] {
            let cfg = Config { subgroup: SubgroupSize::W32, order, ..Config::default() };
            let (out, _) = run_with_images(&m, &cfg, bound.clone(), images.clone())
                .unwrap_or_else(|e| panic!("{name} {stem}: {e:?}"));
            let got: Vec<f32> = words(&out.buffers[0]).into_iter().map(f32::from_bits).collect();
            assert_eq!(*first.get_or_insert_with(|| got.clone()), got, "{name} {stem}");
        }
    }
    first.expect("a profile")
}

/// Numbers below three, one for each thread and the thread after.
fn threes() -> Vec<u32> {
    (0..=THREADS).map(|t| t * 7 % 3).collect()
}

/// What `name` must write: `want(t, in[t], in[t + 1])`.
fn check(name: &str, want: impl Fn(usize, usize, usize) -> u32) {
    let input = threes();
    let want: Vec<f32> = (0..THREADS as usize)
        .map(|t| want(t, input[t] as usize, input[t + 1] as usize) as f32)
        .collect();
    assert_eq!(answer(name, &input), want, "{name}");
    if name != "asked" {
        assert_eq!(expected(name), want, "{name} in samplers.expected");
    }
}

/// The line of `name` in what samplers.mm compares a GPU with.
fn expected(name: &str) -> Vec<f32> {
    let at = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tests/slim_system/samplers.expected");
    let text = std::fs::read_to_string(&at).unwrap_or_else(|e| panic!("samplers.expected: {e}"));
    let line = text.lines().find_map(|l| l.strip_prefix(name)?.strip_prefix(' '));
    line.unwrap_or_else(|| panic!("{name}")).split(' ').map(|v| v.parse().expect("a number")).collect()
}

#[test]
fn a_table_of_samplers() {
    check("table", |_, i, _| PICKS[i]);
}

/// A wrong index reads a word that is no sampler's, zero past the constants' end, and samples through none: zero.
#[test]
fn an_index_outside_the_table() {
    let input: Vec<u32> = (0..=THREADS).collect();
    let want: Vec<f32> =
        (0..THREADS as usize).map(|i| PICKS.get(i).map_or(0.0, |&id| id as f32)).collect();
    assert_eq!(answer("table", &input), want);
}

#[test]
fn a_row_of_a_sampler_and_a_number() {
    check("row", |_, i, _| MODES[i].0 * MODES[i].1);
    check("row_copied", |t, i, next| {
        let (sampler, gain) = MODES[if t & 1 == 1 { next } else { i }];
        sampler * gain
    });
}

#[test]
fn rows_two_deep() {
    check("two_deep", |t, i, _| PAIRS[i & 1][t & 1].0 * PAIRS[i & 1][t & 1].1);
    check("two_deep_copied", |t, i, next| PAIRS[i & 1][t & 1].0 * PAIRS[i & 1][next & 1].1);
}

#[test]
fn a_switch_and_a_question_over_samplers() {
    check("switched", |t, i, _| [TILED, SOFT, if t & 1 == 1 { HARD } else { BOUND }][i]);
    check("asked", |_, i, _| PICKS[i]);
}

#[test]
fn samplers_meet_in_a_loop() {
    check("walked", |t, n, _| {
        let (mut with, mut sum) = (BOUND, 0);
        for i in 0..=n {
            sum = sum * 10 + with;
            with = if i & 1 == 1 { HARD } else { PICKS[(t + i) % 3] };
        }
        sum
    });
}

#[test]
fn a_functions_own_list() {
    check("own_list", |t, i, next| {
        let mut mine = [BOUND, HARD, TILED, PICKS[i]];
        mine[t & 3] = mine[next];
        mine[(t >> 2) & 3]
    });
    check("own_points", |t, i, next| {
        let rows = [[5, 6], [11, 12], [6, 7]];
        let mut mine = [0, 1, 2].map(|k| rows[(i + k) % 3]);
        mine[t % 3] = mine[next];
        mine[(t >> 2) % 3][t & 1]
    });
}

#[test]
fn a_table_passed_to_a_function() {
    check("passed", |t, i, _| PICKS[usize::from(i != 0) + (t >> 4)] + if t & 1 == 1 { OTHER } else { 0 });
}

const LINE: [u32; 3] = [5, 6, 7];
const SQUARE: [u32; 4] = [11, 12, 13, 14];
/// Each row's sampler, points and count.
const BRUSHES: [(u32, &[u32], usize); 12] = [
    (SOFT, &LINE, 3),
    (HARD, &SQUARE, 4),
    (TILED, &LINE, 2),
    (SOFT, &SQUARE, 1),
    (HARD, &LINE, 1),
    (TILED, &SQUARE, 3),
    (SOFT, &LINE, 2),
    (HARD, &SQUARE, 2),
    (TILED, &LINE, 1),
    (SOFT, &SQUARE, 4),
    (HARD, &LINE, 2),
    (TILED, &SQUARE, 1),
];

fn painted((sampler, points, count): (u32, &[u32], usize)) -> u32 {
    sampler * points[count - 1]
}

#[test]
fn a_pointer_that_walks_a_table() {
    check("every_row", |_, i, _| {
        let rows = BRUSHES.into_iter().filter(|row| row.2 == i + 1);
        rows.fold(0, |sum, row| sum * 2 + painted(row))
    });
    let gained = |sum, (sampler, gain): (u32, u32)| sum * 10 + sampler * gain;
    check("rows_before", |_, n, _| MODES[..n].iter().copied().fold(0, gained));
    check("own_rows", |_, i, next| (0..=next).map(|k| MODES[(i + k) % 3]).fold(0, gained));
}

#[test]
fn a_pointer_to_one_row_or_another() {
    check("one_row_or_other", |t, i, next| {
        painted(BRUSHES[if i == 2 { 3 } else if t & 1 == 1 { next } else { 0 }])
    });
}
