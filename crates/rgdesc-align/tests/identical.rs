// BSD 3-Clause License
//
// Copyright (c) 2026, Rohit Goswami
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

//! `IndexFirst` follows readcon-ops `identical`.
//!
//! The two cases below are `test_identical_rejects_a_reused_site` and
//! `test_identical_accepts_a_swap` from that suite. Both frames use a cubic
//! cell of length 40. The species rejection is the same function's element
//! check. The notice is `LICENSE-READCON-OPS`.

use rgdesc_align::{AlignError, Cell, Cloud, IdentityRule, identical};

fn cell() -> Result<Cell, AlignError> {
    Cell::orthorhombic([40.0, 40.0, 40.0], [true, true, true])
}

#[test]
fn test_identical_rejects_a_reused_site() -> Result<(), AlignError> {
    let cell = cell()?;
    let reference = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
    let mobile = [[0.01, 0.0, 0.0], [0.02, 0.0, 0.0]];
    let same = identical(
        Cloud::new(&reference).with_cell(cell),
        Cloud::new(&mobile).with_cell(cell),
        0.1,
        IdentityRule::IndexFirst,
    )?;
    assert!(!same);
    Ok(())
}

#[test]
fn test_identical_accepts_a_swap() -> Result<(), AlignError> {
    let cell = cell()?;
    let reference = [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]];
    let mobile = [[3.01, 0.0, 0.0], [0.01, 0.0, 0.0]];
    let same = identical(
        Cloud::new(&reference).with_cell(cell),
        Cloud::new(&mobile).with_cell(cell),
        0.1,
        IdentityRule::IndexFirst,
    )?;
    assert!(same);
    Ok(())
}

#[test]
fn index_pair_of_a_different_species_is_rejected() -> Result<(), AlignError> {
    let reference = [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]];
    let mobile = [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]];
    let same = identical(
        Cloud::new(&reference).with_species(&[1, 2]),
        Cloud::new(&mobile).with_species(&[2, 2]),
        0.1,
        IdentityRule::IndexFirst,
    )?;
    assert!(!same);
    Ok(())
}

#[test]
fn optimal_uses_the_caller_tolerance_on_the_cell() -> Result<(), AlignError> {
    let points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let left = Cell::orthorhombic([10.0, 10.0, 10.0], [true, true, true])?;
    let right = Cell::orthorhombic([10.002, 10.0, 10.0], [true, true, true])?;
    assert!(identical(
        Cloud::new(&points).with_cell(left),
        Cloud::new(&points).with_cell(right),
        0.1,
        IdentityRule::Optimal,
    )?);
    assert!(!identical(
        Cloud::new(&points).with_cell(left),
        Cloud::new(&points).with_cell(right),
        0.1,
        IdentityRule::IndexFirst,
    )?);
    assert!(!identical(
        Cloud::new(&points).with_cell(left),
        Cloud::new(&points).with_cell(right),
        0.001,
        IdentityRule::Optimal,
    )?);
    let empty: [[f64; 3]; 0] = [];
    assert!(identical(
        Cloud::new(&empty).with_cell(left),
        Cloud::new(&empty).with_cell(right),
        0.1,
        IdentityRule::Optimal,
    )?);
    assert!(!identical(
        Cloud::new(&empty).with_cell(left),
        Cloud::new(&empty).with_cell(right),
        0.1,
        IdentityRule::IndexFirst,
    )?);
    assert!(!identical(
        Cloud::new(&empty).with_cell(left),
        Cloud::new(&empty).with_cell(right),
        0.001,
        IdentityRule::Optimal,
    )?);
    let open = Cell::orthorhombic([10.0, 10.0, 10.0], [true, false, true])?;
    assert!(!identical(
        Cloud::new(&points).with_cell(left),
        Cloud::new(&points).with_cell(open),
        1.0,
        IdentityRule::Optimal,
    )?);
    let near = Cell::orthorhombic([10.00005, 10.0, 10.0], [true, true, true])?;
    assert!(identical(
        Cloud::new(&points).with_cell(left),
        Cloud::new(&points).with_cell(near),
        1e-6,
        IdentityRule::IndexFirst,
    )?);
    assert!(!identical(
        Cloud::new(&points).with_cell(left),
        Cloud::new(&points).with_cell(near),
        1e-6,
        IdentityRule::Optimal,
    )?);
    Ok(())
}

#[test]
fn boxes_that_differ_are_not_identical() -> Result<(), AlignError> {
    let reference = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let left = Cell::orthorhombic([10.0, 10.0, 10.0], [true, true, true])?;
    let right = Cell::orthorhombic([10.001, 10.0, 10.0], [true, true, true])?;
    let same = identical(
        Cloud::new(&reference).with_cell(left),
        Cloud::new(&reference).with_cell(right),
        0.1,
        IdentityRule::IndexFirst,
    )?;
    assert!(!same);
    let one_cell = identical(
        Cloud::new(&reference).with_cell(left),
        &reference[..],
        0.1,
        IdentityRule::IndexFirst,
    )?;
    assert!(!one_cell);
    Ok(())
}
