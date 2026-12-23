//! `to_tensor_map`: labels, values and rejected sizes.

use rgdesc_core::{
    Aggregation, CellSpec, DescError, Descriptor, SoapConfig, SoapDescriptor, SystemView,
};
use rgdesc_metatensor::{MetatensorError, to_tensor_map};

#[test]
fn labels_name_every_row_and_column() {
    let map = to_tensor_map(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3, 7).unwrap();

    assert_eq!(map.keys().names(), ["_"]);
    assert_eq!(map.keys().count(), 1);
    assert_eq!(map.keys()[0][0], 0);

    let block = map.block_by_id(0);
    let samples = block.samples();
    assert_eq!(samples.names(), ["system", "atom"]);
    assert_eq!(samples.count(), 2);
    for (row, &[system, atom]) in samples.iter_fixed_size().enumerate() {
        assert_eq!((system.i32(), atom.usize()), (7, row));
    }
    let properties = block.properties();
    assert_eq!(properties.names(), ["feature"]);
    assert_eq!(properties.count(), 3);
    for (column, &[feature]) in properties.iter_fixed_size().enumerate() {
        assert_eq!(feature.usize(), column);
    }
    assert!(block.components().is_empty());
    assert!(block.gradient_list().is_empty());
}

#[test]
fn values_keep_atoms_in_rows_and_features_in_columns() {
    let positions = [[0.0, 0.0, 0.0], [1.07, 0.0, 0.0], [2.22, 0.1, 0.0]];
    let species = [1, 6, 7];
    let sys = SystemView::new(&positions, Some(&species), CellSpec::Free, None).unwrap();
    let plan = SoapDescriptor::new(SoapConfig {
        max_radial: 3,
        max_angular: 2,
        species_vocab: species.to_vec(),
        aggregation: Aggregation::PerAtom,
        ..SoapConfig::default()
    })
    .unwrap();
    let values = plan.compute(&sys).unwrap();
    let (rows, columns) = (positions.len(), plan.atom_dim());

    let map = to_tensor_map(&values, rows, columns, 0).unwrap();
    let block = map.block_by_id(0);
    let exported = block.values();
    let exported = exported.as_array();
    assert_eq!(exported.shape(), [rows, columns]);
    for row in 0..rows {
        for column in 0..columns {
            let expected = values[row * columns + column];
            assert_eq!(exported[[row, column]].to_bits(), expected.to_bits());
        }
        // The rows differ, so a transposed export would not pass the comparison above.
        let next = (row + 1) % rows;
        assert_ne!(values[row * columns], values[next * columns]);
    }
}

#[test]
fn an_export_without_rows_keeps_its_columns() {
    let map = to_tensor_map(&[], 0, 4, 0).unwrap();
    let block = map.block_by_id(0);
    assert_eq!(block.samples().count(), 0);
    assert_eq!(block.properties().count(), 4);
    assert_eq!(block.values().as_array().shape(), [0, 4]);
}

#[test]
fn wrong_sizes_are_rejected() {
    let values = [0.5; 6];
    for (rows, columns) in [(2, 2), (3, 3), (6, 0), (0, 6), (1, 5)] {
        match to_tensor_map(&values, rows, columns, 0) {
            Err(MetatensorError::Core(DescError::DimensionMismatch { expected, got })) => {
                assert_eq!((expected, got), (rows * columns, values.len()));
            }
            Err(other) => panic!("{rows} x {columns}: unexpected error {other}"),
            Ok(_) => panic!("{rows} x {columns} accepted {} values", values.len()),
        }
    }
}

#[test]
fn sizes_beyond_the_label_range_are_rejected() {
    // `2^63 * 2` wraps to zero, the length of the empty slice.
    assert!(matches!(
        to_tensor_map(&[], 1 << 63, 2, 0),
        Err(MetatensorError::Core(DescError::DimensionMismatch { .. }))
    ));
    // Metatensor labels are `i32`; an empty matrix with more rows has the right length.
    assert!(matches!(
        to_tensor_map(&[], 1 << 31, 0, 0),
        Err(MetatensorError::Backend(_))
    ));
}
