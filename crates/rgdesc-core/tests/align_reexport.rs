//! `rgdesc_core::align` is the alignment crate, with no readcon feature.

use rgdesc_core::align::FitConfig;
use rgdesc_core::{CellSpec, SystemView};

#[test]
fn a_view_lends_a_cloud() {
    let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let species = [1_u32, 1, 8];
    let cell = CellSpec::Orthorhombic {
        lengths: [10.0, 10.0, 10.0],
        periodic: [true, false, false],
    };
    let view = SystemView::new(&positions, Some(&species), cell, None).unwrap();
    let cloud = view.as_cloud().unwrap();
    assert_eq!(cloud.len(), 3);
    assert_eq!(cloud.species(), Some(species.as_slice()));
    let cell = cloud.cell().unwrap();
    assert_eq!(cell.periodic(), [true, false, false]);
}

#[test]
fn a_translation_fits_through_the_reexport() {
    let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let mobile = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]];
    let config = FitConfig::new().with_periodic(rgdesc_core::align::Periodic::Ignore);
    let fit = rgdesc_core::align::fit(&positions, &mobile, &config).unwrap();
    assert!(fit.rmsd < 1e-8, "{}", fit.rmsd);
    assert!(!fit.reflected);
}
