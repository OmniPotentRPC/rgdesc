//! `rgconf` Cap'n Proto binary wire bridge for `rgdesc`.
//!
//! Consumes `rgconf::descriptor_capnp::rg_desc_config` directly from the single
//! source-of-truth `descriptor.capnp` schema owned by `rgconf` — no mirrored
//! schemas and no ad-hoc INI or JSON string parsing across FFI boundaries.

pub use rgconf::descriptor_capnp;

use capnp::message::{Builder, ReaderOptions};
use capnp::serialize;
use rgdesc_core::{
    AceConfig, AceDescriptor, Aggregation, AutoScaleParams, CutoffSmoothing, DescError, Descriptor,
    InverseDistanceConfig, InverseDistanceDescriptor, MorsePairConfig, MorsePairDescriptor,
    Normalization, PullbackConfig, RadialBasisKind, SoapConfig, SoapDescriptor, SteinhardtConfig,
    SteinhardtDescriptor,
};
use thiserror::Error;

const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;
const NM_TO_ANGSTROM: f64 = 10.0;

#[derive(Debug, Error)]
pub enum ConfError {
    #[error("capnp decode/encode error: {0}")]
    Capnp(#[from] capnp::Error),
    #[error("unknown capnp enum discriminant: {0}")]
    NotInSchema(#[from] capnp::NotInSchema),
    #[error("invalid descriptor parameter: {0}")]
    Validation(String),
    #[error(transparent)]
    Core(#[from] DescError),
}

/// Active descriptor family matching `rgconf`'s `descriptor.capnp` `DescriptorFamily`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DescriptorFamily {
    #[default]
    Soap,
    AceNu3,
    InverseDistance,
    MorsePair,
    Steinhardt,
}

/// Canonical strongly-typed descriptor plan configuration (1:1 with `rgconf` `RgDescConfig`).
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedDescriptorConf {
    pub family: DescriptorFamily,
    pub soap: SoapConfig,
    pub ace: AceConfig,
    pub inverse_distance: InverseDistanceConfig,
    pub morse: MorsePairConfig,
    pub steinhardt: SteinhardtConfig,
    pub pullback: PullbackConfig,
}

impl Default for ResolvedDescriptorConf {
    fn default() -> Self {
        Self {
            family: DescriptorFamily::Soap,
            soap: SoapConfig::default(),
            ace: AceConfig::default(),
            inverse_distance: InverseDistanceConfig::default(),
            morse: MorsePairConfig::default(),
            steinhardt: SteinhardtConfig::default(),
            pullback: PullbackConfig::default(),
        }
    }
}

/// Convert a length value from `"angstrom"`, `"bohr"`, or `"nm"` into Angstrom.
pub fn length_to_angstrom(value: f64, unit: &str) -> Result<f64, ConfError> {
    match unit.trim().to_ascii_lowercase().as_str() {
        "" | "a" | "ang" | "angstrom" | "angstroms" => Ok(value),
        "bohr" | "au" | "a0" => Ok(value * BOHR_TO_ANGSTROM),
        "nm" | "nanometer" | "nanometers" => Ok(value * NM_TO_ANGSTROM),
        other => Err(ConfError::Validation(format!(
            "unsupported length unit '{other}'"
        ))),
    }
}

fn map_radial(k: descriptor_capnp::RadialBasisKind) -> RadialBasisKind {
    match k {
        descriptor_capnp::RadialBasisKind::Gto => RadialBasisKind::Gto,
        descriptor_capnp::RadialBasisKind::Chebyshev => RadialBasisKind::Chebyshev,
        descriptor_capnp::RadialBasisKind::SphericalBessel => RadialBasisKind::SphericalBessel,
    }
}

fn unmap_radial(k: RadialBasisKind) -> descriptor_capnp::RadialBasisKind {
    match k {
        RadialBasisKind::Gto => descriptor_capnp::RadialBasisKind::Gto,
        RadialBasisKind::Chebyshev => descriptor_capnp::RadialBasisKind::Chebyshev,
        RadialBasisKind::SphericalBessel => descriptor_capnp::RadialBasisKind::SphericalBessel,
    }
}

fn map_smoothing(k: descriptor_capnp::CutoffSmoothingKind, width: f64) -> CutoffSmoothing {
    match k {
        descriptor_capnp::CutoffSmoothingKind::ShiftedCosine => {
            CutoffSmoothing::ShiftedCosine { width }
        }
        descriptor_capnp::CutoffSmoothingKind::PolynomialC2 => {
            CutoffSmoothing::PolynomialC2 { width }
        }
        descriptor_capnp::CutoffSmoothingKind::None => CutoffSmoothing::None,
    }
}

fn unmap_smoothing(s: CutoffSmoothing) -> (descriptor_capnp::CutoffSmoothingKind, f64) {
    match s {
        CutoffSmoothing::ShiftedCosine { width } => {
            (descriptor_capnp::CutoffSmoothingKind::ShiftedCosine, width)
        }
        CutoffSmoothing::PolynomialC2 { width } => {
            (descriptor_capnp::CutoffSmoothingKind::PolynomialC2, width)
        }
        CutoffSmoothing::None => (descriptor_capnp::CutoffSmoothingKind::None, 0.0),
    }
}

fn map_aggregation(k: descriptor_capnp::AggregationKind) -> Aggregation {
    match k {
        descriptor_capnp::AggregationKind::PerAtom => Aggregation::PerAtom,
        descriptor_capnp::AggregationKind::SystemMean => Aggregation::SystemMean,
        descriptor_capnp::AggregationKind::SystemSum => Aggregation::SystemSum,
        descriptor_capnp::AggregationKind::SpeciesMean => Aggregation::SpeciesMean,
        descriptor_capnp::AggregationKind::SpeciesLeftover => Aggregation::SpeciesLeftover,
    }
}

fn unmap_aggregation(a: Aggregation) -> descriptor_capnp::AggregationKind {
    match a {
        Aggregation::PerAtom => descriptor_capnp::AggregationKind::PerAtom,
        Aggregation::SystemMean => descriptor_capnp::AggregationKind::SystemMean,
        Aggregation::SystemSum => descriptor_capnp::AggregationKind::SystemSum,
        Aggregation::SpeciesMean => descriptor_capnp::AggregationKind::SpeciesMean,
        Aggregation::SpeciesLeftover => descriptor_capnp::AggregationKind::SpeciesLeftover,
    }
}

fn map_normalization(k: descriptor_capnp::NormalizationKind) -> Normalization {
    match k {
        descriptor_capnp::NormalizationKind::None => Normalization::None,
        descriptor_capnp::NormalizationKind::L2Unit => Normalization::L2Unit,
        descriptor_capnp::NormalizationKind::ContractiveL2 => Normalization::ContractiveL2,
    }
}

fn unmap_normalization(n: Normalization) -> descriptor_capnp::NormalizationKind {
    match n {
        Normalization::None => descriptor_capnp::NormalizationKind::None,
        Normalization::L2Unit => descriptor_capnp::NormalizationKind::L2Unit,
        Normalization::ContractiveL2 => descriptor_capnp::NormalizationKind::ContractiveL2,
    }
}

/// Decode an `rgconf` `RgDescConfig` Cap'n Proto reader into [`ResolvedDescriptorConf`].
pub fn from_capnp_reader(
    root: descriptor_capnp::rg_desc_config::Reader<'_>,
) -> Result<ResolvedDescriptorConf, ConfError> {
    let mut cfg = ResolvedDescriptorConf::default();

    if root.has_descriptor() {
        let d = root.get_descriptor()?;
        cfg.family = match d.get_family()? {
            descriptor_capnp::DescriptorFamily::Soap => DescriptorFamily::Soap,
            descriptor_capnp::DescriptorFamily::AceNu3 => DescriptorFamily::AceNu3,
            descriptor_capnp::DescriptorFamily::InverseDistance => {
                DescriptorFamily::InverseDistance
            }
            descriptor_capnp::DescriptorFamily::MorsePair => DescriptorFamily::MorsePair,
            descriptor_capnp::DescriptorFamily::Steinhardt => DescriptorFamily::Steinhardt,
            descriptor_capnp::DescriptorFamily::UniversalComposite
            | descriptor_capnp::DescriptorFamily::ExternalProvider => {
                return Err(ConfError::Validation(
                    "universalComposite/externalProvider require a runtime provider callback"
                        .into(),
                ));
            }
        };
        let aggregation = map_aggregation(d.get_aggregation()?);
        let normalization = map_normalization(d.get_normalization()?);

        if d.has_soap() {
            let s = d.get_soap()?;
            let vocab: Vec<u32> = if s.has_species_vocab() {
                s.get_species_vocab()?.iter().collect()
            } else {
                Vec::new()
            };
            let auto_scale = if s.get_auto_scale_from_rnn() {
                Some(AutoScaleParams {
                    cutoff_factor: s.get_auto_cutoff_factor(),
                    gaussian_factor: s.get_auto_gaussian_factor(),
                    smoothing_factor: s.get_auto_smoothing_factor(),
                })
            } else {
                None
            };
            cfg.soap = SoapConfig {
                cutoff: s.get_cutoff_angstrom(),
                smoothing: map_smoothing(s.get_smoothing()?, s.get_smoothing_width_angstrom()),
                radial_basis: map_radial(s.get_radial_basis()?),
                gaussian_width: s.get_gaussian_width_angstrom(),
                max_radial: s.get_max_radial() as usize,
                max_angular: s.get_max_angular() as usize,
                include_l0: s.get_include_l0(),
                off_diagonal_sqrt2: s.get_off_diagonal_sqrt2(),
                center_atom_weight: s.get_center_atom_weight(),
                species_vocab: vocab,
                auto_scale,
                aggregation,
                normalization,
            };
        } else {
            cfg.soap.aggregation = aggregation;
            cfg.soap.normalization = normalization;
        }

        if d.has_ace() {
            let a = d.get_ace()?;
            let vocab: Vec<u32> = if a.has_species_vocab() {
                a.get_species_vocab()?.iter().collect()
            } else {
                Vec::new()
            };
            cfg.ace = AceConfig {
                cutoff: a.get_cutoff_angstrom(),
                smoothing: map_smoothing(a.get_smoothing()?, a.get_smoothing_width_angstrom()),
                radial_basis: map_radial(a.get_radial_basis()?),
                gaussian_width: a.get_gaussian_width_angstrom(),
                max_radial: a.get_max_radial() as usize,
                max_angular: a.get_max_angular() as usize,
                species_vocab: vocab,
                aggregation,
                normalization,
            };
        } else {
            cfg.ace.aggregation = aggregation;
            cfg.ace.normalization = normalization;
        }

        if d.has_pair() {
            let p = d.get_pair()?;
            cfg.inverse_distance = InverseDistanceConfig {
                eps: p.get_eps(),
                include_moving_frozen: p.get_include_moving_frozen(),
            };
            cfg.morse = MorsePairConfig {
                alpha: p.get_morse_alpha(),
                beta: p.get_morse_beta(),
                r_eq: p.get_r_eq_angstrom(),
            };
        }

        if d.has_steinhardt() {
            let st = d.get_steinhardt()?;
            let l_values: Vec<usize> = if st.has_l_values() {
                st.get_l_values()?.iter().map(|v| v as usize).collect()
            } else {
                vec![4, 6, 8]
            };
            cfg.steinhardt = SteinhardtConfig {
                cutoff: st.get_cutoff_angstrom(),
                smoothing: map_smoothing(st.get_smoothing()?, st.get_smoothing_width_angstrom()),
                l_values,
                averaged_qbar: st.get_averaged_qbar(),
                norm_eps: st.get_norm_eps(),
                aggregation,
                normalization,
            };
        } else {
            cfg.steinhardt.aggregation = aggregation;
            cfg.steinhardt.normalization = normalization;
        }
    }

    if root.has_pullback() {
        let pb = root.get_pullback()?;
        cfg.pullback = PullbackConfig {
            damping: pb.get_tikhonov_damping(),
            trust_radius: pb.get_max_cart_move_angstrom(),
            length_scale: pb.get_length_scale_angstrom(),
        };
    }

    Ok(cfg)
}

/// Decode a framed binary Cap'n Proto `rgconf::descriptor_capnp::rg_desc_config` message.
pub fn from_capnp_bytes(mut bytes: &[u8]) -> Result<ResolvedDescriptorConf, ConfError> {
    if bytes.is_empty() {
        return Err(ConfError::Validation(
            "empty Cap'n Proto RgDescConfig buffer".into(),
        ));
    }
    let msg = serialize::read_message(&mut bytes, ReaderOptions::new())?;
    let root = msg.get_root::<descriptor_capnp::rg_desc_config::Reader<'_>>()?;
    from_capnp_reader(root)
}

/// Populate an `rgconf` `RgDescConfig` Cap'n Proto builder from [`ResolvedDescriptorConf`].
pub fn write_capnp_builder(
    cfg: &ResolvedDescriptorConf,
    mut root: descriptor_capnp::rg_desc_config::Builder<'_>,
) {
    let (agg, norm) = match cfg.family {
        DescriptorFamily::Soap => (cfg.soap.aggregation, cfg.soap.normalization),
        DescriptorFamily::AceNu3 => (cfg.ace.aggregation, cfg.ace.normalization),
        DescriptorFamily::Steinhardt => (cfg.steinhardt.aggregation, cfg.steinhardt.normalization),
        DescriptorFamily::InverseDistance | DescriptorFamily::MorsePair => {
            (Aggregation::PerAtom, Normalization::None)
        }
    };

    {
        let mut d = root.reborrow().init_descriptor();
        d.set_family(match cfg.family {
            DescriptorFamily::Soap => descriptor_capnp::DescriptorFamily::Soap,
            DescriptorFamily::AceNu3 => descriptor_capnp::DescriptorFamily::AceNu3,
            DescriptorFamily::InverseDistance => {
                descriptor_capnp::DescriptorFamily::InverseDistance
            }
            DescriptorFamily::MorsePair => descriptor_capnp::DescriptorFamily::MorsePair,
            DescriptorFamily::Steinhardt => descriptor_capnp::DescriptorFamily::Steinhardt,
        });
        d.set_aggregation(unmap_aggregation(agg));
        d.set_normalization(unmap_normalization(norm));

        {
            let mut s = d.reborrow().init_soap();
            let (sk, sw) = unmap_smoothing(cfg.soap.smoothing);
            s.set_cutoff_angstrom(cfg.soap.cutoff);
            s.set_smoothing(sk);
            s.set_smoothing_width_angstrom(sw);
            s.set_gaussian_width_angstrom(cfg.soap.gaussian_width);
            s.set_max_radial(cfg.soap.max_radial as u32);
            s.set_max_angular(cfg.soap.max_angular as u32);
            s.set_radial_basis(unmap_radial(cfg.soap.radial_basis));
            s.set_include_l0(cfg.soap.include_l0);
            s.set_off_diagonal_sqrt2(cfg.soap.off_diagonal_sqrt2);
            s.set_center_atom_weight(cfg.soap.center_atom_weight);
            if !cfg.soap.species_vocab.is_empty() {
                let mut list = s
                    .reborrow()
                    .init_species_vocab(cfg.soap.species_vocab.len() as u32);
                for (i, &z) in cfg.soap.species_vocab.iter().enumerate() {
                    list.set(i as u32, z);
                }
            }
            if let Some(a) = cfg.soap.auto_scale {
                s.set_auto_scale_from_rnn(true);
                s.set_auto_cutoff_factor(a.cutoff_factor);
                s.set_auto_gaussian_factor(a.gaussian_factor);
                s.set_auto_smoothing_factor(a.smoothing_factor);
            } else {
                s.set_auto_scale_from_rnn(false);
            }
        }

        {
            let mut a = d.reborrow().init_ace();
            let (sk, sw) = unmap_smoothing(cfg.ace.smoothing);
            a.set_cutoff_angstrom(cfg.ace.cutoff);
            a.set_smoothing(sk);
            a.set_smoothing_width_angstrom(sw);
            a.set_gaussian_width_angstrom(cfg.ace.gaussian_width);
            a.set_max_radial(cfg.ace.max_radial as u32);
            a.set_max_angular(cfg.ace.max_angular as u32);
            a.set_radial_basis(unmap_radial(cfg.ace.radial_basis));
            if !cfg.ace.species_vocab.is_empty() {
                let mut list = a
                    .reborrow()
                    .init_species_vocab(cfg.ace.species_vocab.len() as u32);
                for (i, &z) in cfg.ace.species_vocab.iter().enumerate() {
                    list.set(i as u32, z);
                }
            }
        }

        {
            let mut p = d.reborrow().init_pair();
            p.set_eps(cfg.inverse_distance.eps);
            p.set_include_moving_frozen(cfg.inverse_distance.include_moving_frozen);
            p.set_morse_alpha(cfg.morse.alpha);
            p.set_morse_beta(cfg.morse.beta);
            p.set_r_eq_angstrom(cfg.morse.r_eq);
        }

        {
            let mut st = d.init_steinhardt();
            let (sk, sw) = unmap_smoothing(cfg.steinhardt.smoothing);
            st.set_cutoff_angstrom(cfg.steinhardt.cutoff);
            st.set_smoothing(sk);
            st.set_smoothing_width_angstrom(sw);
            st.set_averaged_qbar(cfg.steinhardt.averaged_qbar);
            st.set_norm_eps(cfg.steinhardt.norm_eps);
            let mut list = st
                .reborrow()
                .init_l_values(cfg.steinhardt.l_values.len() as u32);
            for (i, &l) in cfg.steinhardt.l_values.iter().enumerate() {
                list.set(i as u32, l as u32);
            }
        }
    }

    {
        let mut pb = root.init_pullback();
        pb.set_tikhonov_damping(cfg.pullback.damping);
        pb.set_max_cart_move_angstrom(cfg.pullback.trust_radius);
        pb.set_length_scale_angstrom(cfg.pullback.length_scale);
    }
}

/// Encode [`ResolvedDescriptorConf`] into a framed binary Cap'n Proto `RgDescConfig` buffer.
pub fn to_capnp_bytes(cfg: &ResolvedDescriptorConf) -> Result<Vec<u8>, ConfError> {
    let mut msg = Builder::new_default();
    let root = msg.init_root::<descriptor_capnp::rg_desc_config::Builder<'_>>();
    write_capnp_builder(cfg, root);
    let mut out = Vec::new();
    serialize::write_message(&mut out, &msg)?;
    Ok(out)
}

/// Construct a boxed [`Descriptor`] directly from a [`ResolvedDescriptorConf`].
pub fn build_descriptor(cfg: &ResolvedDescriptorConf) -> Result<Box<dyn Descriptor>, ConfError> {
    match cfg.family {
        DescriptorFamily::Soap => Ok(Box::new(SoapDescriptor::new(cfg.soap.clone())?)),
        DescriptorFamily::AceNu3 => Ok(Box::new(AceDescriptor::new(cfg.ace.clone())?)),
        DescriptorFamily::InverseDistance => Ok(Box::new(InverseDistanceDescriptor::new(
            cfg.inverse_distance.clone(),
        ))),
        DescriptorFamily::MorsePair => Ok(Box::new(MorsePairDescriptor::new(cfg.morse.clone())?)),
        DescriptorFamily::Steinhardt => {
            Ok(Box::new(SteinhardtDescriptor::new(cfg.steinhardt.clone())?))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgconf_capnp_binary_round_trip_soap_and_ace() {
        let mut cfg = ResolvedDescriptorConf {
            family: DescriptorFamily::Soap,
            ..Default::default()
        };
        cfg.soap.cutoff = 4.5;
        cfg.soap.gaussian_width = 0.35;
        cfg.soap.max_radial = 8;
        cfg.soap.max_angular = 6;
        cfg.soap.species_vocab = vec![1, 6, 7];
        cfg.soap.auto_scale = Some(AutoScaleParams {
            cutoff_factor: 1.4,
            gaussian_factor: 0.13,
            smoothing_factor: 0.16,
        });
        cfg.pullback.damping = 0.01;
        cfg.pullback.trust_radius = 0.05;

        let bytes = to_capnp_bytes(&cfg).unwrap();
        let decoded = from_capnp_bytes(&bytes).unwrap();
        assert_eq!(decoded.family, cfg.family);
        assert_eq!(decoded.soap, cfg.soap);
        assert_eq!(decoded.pullback, cfg.pullback);
        let plan = build_descriptor(&decoded).unwrap();
        assert_eq!(plan.schema().family, "soap");

        let mut ace_cfg = ResolvedDescriptorConf {
            family: DescriptorFamily::AceNu3,
            ..Default::default()
        };
        ace_cfg.ace.max_radial = 3;
        ace_cfg.ace.max_angular = 2;
        let ace_bytes = to_capnp_bytes(&ace_cfg).unwrap();
        let ace_decoded = from_capnp_bytes(&ace_bytes).unwrap();
        assert_eq!(ace_decoded.family, DescriptorFamily::AceNu3);
        assert_eq!(
            build_descriptor(&ace_decoded).unwrap().schema().family,
            "ace_nu3"
        );
    }
}
