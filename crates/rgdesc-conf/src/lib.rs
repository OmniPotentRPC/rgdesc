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
    check_ge("length", value, 0.0)?;
    match unit.trim().to_ascii_lowercase().as_str() {
        "" | "a" | "ang" | "angstrom" | "angstroms" => Ok(value),
        "bohr" | "au" | "a0" => Ok(value * BOHR_TO_ANGSTROM),
        "nm" | "nanometer" | "nanometers" => Ok(value * NM_TO_ANGSTROM),
        other => Err(ConfError::Validation(format!(
            "unsupported length unit '{other}'"
        ))),
    }
}

fn check_ge(name: &str, value: f64, min: f64) -> Result<(), ConfError> {
    if value.is_finite() && value >= min {
        Ok(())
    } else {
        Err(ConfError::Validation(format!(
            "{name} must be finite and >= {min}, got {value}"
        )))
    }
}

fn check_gt(name: &str, value: f64, min: f64) -> Result<(), ConfError> {
    if value.is_finite() && value > min {
        Ok(())
    } else {
        Err(ConfError::Validation(format!(
            "{name} must be finite and > {min}, got {value}"
        )))
    }
}

fn check_u32_count(name: &str, value: u32, min: u32) -> Result<usize, ConfError> {
    if value < min {
        return Err(ConfError::Validation(format!(
            "{name} must be >= {min}, got {value}"
        )));
    }
    usize::try_from(value)
        .map_err(|_| ConfError::Validation(format!("{name} value {value} does not fit usize")))
}

fn check_usize_count(name: &str, value: usize, min: usize) -> Result<u32, ConfError> {
    if value < min {
        return Err(ConfError::Validation(format!(
            "{name} must be >= {min}, got {value}"
        )));
    }
    u32::try_from(value)
        .map_err(|_| ConfError::Validation(format!("{name} value {value} does not fit u32")))
}

fn check_l_u32(value: u32) -> Result<usize, ConfError> {
    let l = usize::try_from(value).map_err(|_| {
        ConfError::Validation(format!(
            "steinhardt.lValues entry {value} does not fit usize"
        ))
    })?;
    let side = l.checked_add(1).ok_or_else(|| {
        ConfError::Validation(format!("steinhardt.lValues entry {value} overflows"))
    })?;
    if side.checked_mul(side).is_none() {
        return Err(ConfError::Validation(format!(
            "steinhardt.lValues entry {value} overflows"
        )));
    }
    Ok(l)
}

fn check_l_usize(value: usize) -> Result<u32, ConfError> {
    let wire = u32::try_from(value).map_err(|_| {
        ConfError::Validation(format!("steinhardt.lValues entry {value} does not fit u32"))
    })?;
    let _ = check_l_u32(wire)?;
    Ok(wire)
}

fn check_smoothing(smoothing: CutoffSmoothing, name: &str) -> Result<(), ConfError> {
    match smoothing {
        CutoffSmoothing::ShiftedCosine { width } | CutoffSmoothing::PolynomialC2 { width } => {
            check_ge(name, width, 0.0)
        }
        CutoffSmoothing::None => Ok(()),
    }
}

fn check_soap_angular(include_l0: bool, max_angular: usize) -> Result<(), ConfError> {
    if !include_l0 && max_angular == 0 {
        Err(ConfError::Validation(
            "soap includeL0=false requires maxAngular >= 1".into(),
        ))
    } else {
        Ok(())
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

fn map_family(kind: descriptor_capnp::DescriptorFamily) -> Result<DescriptorFamily, ConfError> {
    match kind {
        descriptor_capnp::DescriptorFamily::Soap => Ok(DescriptorFamily::Soap),
        descriptor_capnp::DescriptorFamily::AceNu3 => Ok(DescriptorFamily::AceNu3),
        descriptor_capnp::DescriptorFamily::InverseDistance => {
            Ok(DescriptorFamily::InverseDistance)
        }
        descriptor_capnp::DescriptorFamily::MorsePair => Ok(DescriptorFamily::MorsePair),
        descriptor_capnp::DescriptorFamily::Steinhardt => Ok(DescriptorFamily::Steinhardt),
        descriptor_capnp::DescriptorFamily::UniversalComposite
        | descriptor_capnp::DescriptorFamily::ExternalProvider => Err(ConfError::Validation(
            "universalComposite/externalProvider require a runtime provider callback".into(),
        )),
    }
}

fn read_smoothing(
    kind: Result<descriptor_capnp::CutoffSmoothingKind, capnp::NotInSchema>,
    width: f64,
    name: &str,
) -> Result<CutoffSmoothing, ConfError> {
    let kind = kind?;
    check_ge(name, width, 0.0)?;
    Ok(map_smoothing(kind, width))
}

fn read_vocab(list: capnp::primitive_list::Reader<'_, u32>) -> Result<Vec<u32>, ConfError> {
    let n = usize::try_from(list.len()).map_err(|_| {
        ConfError::Validation(format!(
            "speciesVocab length {} does not fit usize",
            list.len()
        ))
    })?;
    let mut out = Vec::with_capacity(n);
    for z in list.iter() {
        out.push(z);
    }
    Ok(out)
}

fn read_l_values(
    st: descriptor_capnp::steinhardt_params::Reader<'_>,
) -> Result<Vec<usize>, ConfError> {
    let list = st.get_l_values()?;
    let mut out = Vec::new();
    for value in list.iter() {
        out.push(check_l_u32(value)?);
    }
    if !out.is_empty() {
        return Ok(out);
    }
    if st.has_l_values() {
        return Err(ConfError::Validation(
            "steinhardt.lValues must be non-empty".into(),
        ));
    }
    // Null list: schema default is [4, 6, 8]. Some capnp builds surface that
    // default only through the getter; if the getter yields an empty list, keep
    // the schema default instead of the divergent Rust default.
    Ok(vec![4, 6, 8])
}

fn read_auto_scale(
    enabled: bool,
    cutoff_factor: f64,
    gaussian_factor: f64,
    smoothing_factor: f64,
) -> Result<Option<AutoScaleParams>, ConfError> {
    check_gt("soap.autoCutoffFactor", cutoff_factor, 0.0)?;
    check_gt("soap.autoGaussianFactor", gaussian_factor, 0.0)?;
    check_ge("soap.autoSmoothingFactor", smoothing_factor, 0.0)?;
    if !enabled {
        return Ok(None);
    }
    Ok(Some(AutoScaleParams {
        cutoff_factor,
        gaussian_factor,
        smoothing_factor,
    }))
}

fn read_soap(
    s: descriptor_capnp::soap_params::Reader<'_>,
    aggregation: Aggregation,
    normalization: Normalization,
) -> Result<SoapConfig, ConfError> {
    let cutoff = s.get_cutoff_angstrom();
    let gaussian_width = s.get_gaussian_width_angstrom();
    let max_radial = check_u32_count("soap.maxRadial", s.get_max_radial(), 1)?;
    let max_angular = check_u32_count("soap.maxAngular", s.get_max_angular(), 0)?;
    let include_l0 = s.get_include_l0();
    let center_atom_weight = s.get_center_atom_weight();
    check_gt("soap.cutoffAngstrom", cutoff, 0.0)?;
    check_gt("soap.gaussianWidthAngstrom", gaussian_width, 0.0)?;
    check_ge("soap.centerAtomWeight", center_atom_weight, 0.0)?;
    check_soap_angular(include_l0, max_angular)?;
    let smoothing = read_smoothing(
        s.get_smoothing(),
        s.get_smoothing_width_angstrom(),
        "soap.smoothingWidthAngstrom",
    )?;
    let radial_basis = map_radial(s.get_radial_basis()?);
    let species_vocab = read_vocab(s.get_species_vocab()?)?;
    let auto_scale = read_auto_scale(
        s.get_auto_scale_from_rnn(),
        s.get_auto_cutoff_factor(),
        s.get_auto_gaussian_factor(),
        s.get_auto_smoothing_factor(),
    )?;
    Ok(SoapConfig {
        cutoff,
        smoothing,
        radial_basis,
        gaussian_width,
        max_radial,
        max_angular,
        include_l0,
        off_diagonal_sqrt2: s.get_off_diagonal_sqrt2(),
        center_atom_weight,
        species_vocab,
        auto_scale,
        aggregation,
        normalization,
    })
}

fn read_ace(
    a: descriptor_capnp::ace_params::Reader<'_>,
    aggregation: Aggregation,
    normalization: Normalization,
) -> Result<AceConfig, ConfError> {
    let order = a.get_correlation_order();
    if order != 3 {
        return Err(ConfError::Validation(format!(
            "ace.correlationOrder must be 3, got {order}"
        )));
    }
    let cutoff = a.get_cutoff_angstrom();
    let gaussian_width = a.get_gaussian_width_angstrom();
    let max_radial = check_u32_count("ace.maxRadial", a.get_max_radial(), 1)?;
    let max_angular = check_u32_count("ace.maxAngular", a.get_max_angular(), 0)?;
    check_gt("ace.cutoffAngstrom", cutoff, 0.0)?;
    check_gt("ace.gaussianWidthAngstrom", gaussian_width, 0.0)?;
    let smoothing = read_smoothing(
        a.get_smoothing(),
        a.get_smoothing_width_angstrom(),
        "ace.smoothingWidthAngstrom",
    )?;
    Ok(AceConfig {
        cutoff,
        smoothing,
        radial_basis: map_radial(a.get_radial_basis()?),
        gaussian_width,
        max_radial,
        max_angular,
        species_vocab: read_vocab(a.get_species_vocab()?)?,
        aggregation,
        normalization,
    })
}

fn read_pair(
    p: descriptor_capnp::pair_params::Reader<'_>,
) -> Result<(InverseDistanceConfig, MorsePairConfig), ConfError> {
    let eps = p.get_eps();
    let alpha = p.get_morse_alpha();
    let beta = p.get_morse_beta();
    let r_eq = p.get_r_eq_angstrom();
    check_gt("pair.cutoffAngstrom", p.get_cutoff_angstrom(), 0.0)?;
    check_ge("pair.eps", eps, 0.0)?;
    check_gt("pair.morseAlpha", alpha, 0.0)?;
    check_ge("pair.morseBeta", beta, 0.0)?;
    check_gt("pair.rEqAngstrom", r_eq, 0.0)?;
    Ok((
        InverseDistanceConfig {
            eps,
            include_moving_frozen: p.get_include_moving_frozen(),
        },
        MorsePairConfig { alpha, beta, r_eq },
    ))
}

fn read_steinhardt(
    st: descriptor_capnp::steinhardt_params::Reader<'_>,
    aggregation: Aggregation,
    normalization: Normalization,
) -> Result<SteinhardtConfig, ConfError> {
    if st.get_voronoi_weighted() {
        return Err(ConfError::Validation(
            "steinhardt.voronoiWeighted=true is not supported".into(),
        ));
    }
    let cutoff = st.get_cutoff_angstrom();
    let norm_eps = st.get_norm_eps();
    check_gt("steinhardt.cutoffAngstrom", cutoff, 0.0)?;
    check_ge("steinhardt.normEps", norm_eps, 0.0)?;
    let smoothing = read_smoothing(
        st.get_smoothing(),
        st.get_smoothing_width_angstrom(),
        "steinhardt.smoothingWidthAngstrom",
    )?;
    Ok(SteinhardtConfig {
        cutoff,
        smoothing,
        l_values: read_l_values(st)?,
        averaged_qbar: st.get_averaged_qbar(),
        norm_eps,
        aggregation,
        normalization,
    })
}

fn read_pullback(
    pb: descriptor_capnp::pullback_params::Reader<'_>,
) -> Result<PullbackConfig, ConfError> {
    let damping = pb.get_tikhonov_damping();
    let trust_radius = pb.get_max_cart_move_angstrom();
    let length_scale = pb.get_length_scale_angstrom();
    check_ge("pullback.tikhonovDamping", damping, 0.0)?;
    check_gt("pullback.maxCartMoveAngstrom", trust_radius, 0.0)?;
    check_gt("pullback.lengthScaleAngstrom", length_scale, 0.0)?;
    Ok(PullbackConfig {
        damping,
        trust_radius,
        length_scale,
    })
}

fn parse_descriptor(
    d: descriptor_capnp::descriptor_config::Reader<'_>,
) -> Result<ResolvedDescriptorConf, ConfError> {
    let family = map_family(d.get_family()?)?;
    let aggregation = map_aggregation(d.get_aggregation()?);
    let normalization = map_normalization(d.get_normalization()?);
    // Read every group before building the result. Null nested structs still
    // yield schema defaults from the capnp getters (zero wire XOR default mask).
    let soap = read_soap(d.get_soap()?, aggregation, normalization)?;
    let ace = read_ace(d.get_ace()?, aggregation, normalization)?;
    let (inverse_distance, morse) = read_pair(d.get_pair()?)?;
    let steinhardt = read_steinhardt(d.get_steinhardt()?, aggregation, normalization)?;
    Ok(ResolvedDescriptorConf {
        family,
        soap,
        ace,
        inverse_distance,
        morse,
        steinhardt,
        pullback: PullbackConfig::default(),
    })
}

fn indexed_u32(name: &str, values: &[u32]) -> Result<Vec<(u32, u32)>, ConfError> {
    let mut out = Vec::with_capacity(values.len());
    for (i, &value) in values.iter().enumerate() {
        let idx = u32::try_from(i)
            .map_err(|_| ConfError::Validation(format!("{name} index {i} does not fit u32")))?;
        out.push((idx, value));
    }
    Ok(out)
}

fn validate_resolved(cfg: &ResolvedDescriptorConf) -> Result<(), ConfError> {
    check_gt("soap.cutoffAngstrom", cfg.soap.cutoff, 0.0)?;
    check_gt("soap.gaussianWidthAngstrom", cfg.soap.gaussian_width, 0.0)?;
    check_ge("soap.centerAtomWeight", cfg.soap.center_atom_weight, 0.0)?;
    check_smoothing(cfg.soap.smoothing, "soap.smoothingWidthAngstrom")?;
    let _ = check_usize_count("soap.maxRadial", cfg.soap.max_radial, 1)?;
    let _ = check_usize_count("soap.maxAngular", cfg.soap.max_angular, 0)?;
    check_soap_angular(cfg.soap.include_l0, cfg.soap.max_angular)?;
    let _ = check_usize_count("soap.speciesVocab", cfg.soap.species_vocab.len(), 0)?;
    if let Some(auto) = cfg.soap.auto_scale {
        check_gt("soap.autoCutoffFactor", auto.cutoff_factor, 0.0)?;
        check_gt("soap.autoGaussianFactor", auto.gaussian_factor, 0.0)?;
        check_ge("soap.autoSmoothingFactor", auto.smoothing_factor, 0.0)?;
    }

    check_gt("ace.cutoffAngstrom", cfg.ace.cutoff, 0.0)?;
    check_gt("ace.gaussianWidthAngstrom", cfg.ace.gaussian_width, 0.0)?;
    check_smoothing(cfg.ace.smoothing, "ace.smoothingWidthAngstrom")?;
    let _ = check_usize_count("ace.maxRadial", cfg.ace.max_radial, 1)?;
    let _ = check_usize_count("ace.maxAngular", cfg.ace.max_angular, 0)?;
    let _ = check_usize_count("ace.speciesVocab", cfg.ace.species_vocab.len(), 0)?;

    check_ge("pair.eps", cfg.inverse_distance.eps, 0.0)?;
    check_gt("pair.morseAlpha", cfg.morse.alpha, 0.0)?;
    check_ge("pair.morseBeta", cfg.morse.beta, 0.0)?;
    check_gt("pair.rEqAngstrom", cfg.morse.r_eq, 0.0)?;

    check_gt("steinhardt.cutoffAngstrom", cfg.steinhardt.cutoff, 0.0)?;
    check_ge("steinhardt.normEps", cfg.steinhardt.norm_eps, 0.0)?;
    check_smoothing(
        cfg.steinhardt.smoothing,
        "steinhardt.smoothingWidthAngstrom",
    )?;
    if cfg.steinhardt.l_values.is_empty() {
        return Err(ConfError::Validation(
            "steinhardt.lValues must be non-empty".into(),
        ));
    }
    let _ = check_usize_count("steinhardt.lValues", cfg.steinhardt.l_values.len(), 1)?;
    for &l in &cfg.steinhardt.l_values {
        let _ = check_l_usize(l)?;
    }

    check_ge("pullback.tikhonovDamping", cfg.pullback.damping, 0.0)?;
    check_gt(
        "pullback.maxCartMoveAngstrom",
        cfg.pullback.trust_radius,
        0.0,
    )?;
    check_gt(
        "pullback.lengthScaleAngstrom",
        cfg.pullback.length_scale,
        0.0,
    )?;
    Ok(())
}

/// Decode an `rgconf` `RgDescConfig` Cap'n Proto reader into [`ResolvedDescriptorConf`].
///
/// An absent `descriptor` or `pullback` pointer preserves [`ResolvedDescriptorConf`]
/// defaults. A present descriptor reads every nested group, so a null child struct
/// resolves to the `descriptor.capnp` field defaults. Numeric bounds are checked
/// before the result is assembled; on error no config is returned.
pub fn from_capnp_reader(
    root: descriptor_capnp::rg_desc_config::Reader<'_>,
) -> Result<ResolvedDescriptorConf, ConfError> {
    let base = if root.has_descriptor() {
        parse_descriptor(root.get_descriptor()?)?
    } else {
        ResolvedDescriptorConf::default()
    };
    let pullback = if root.has_pullback() {
        read_pullback(root.get_pullback()?)?
    } else {
        base.pullback
    };
    Ok(ResolvedDescriptorConf { pullback, ..base })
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
///
/// Bounds and integer ranges are checked before `root` is modified. On error the
/// builder is left untouched.
pub fn write_capnp_builder(
    cfg: &ResolvedDescriptorConf,
    mut root: descriptor_capnp::rg_desc_config::Builder<'_>,
) -> Result<(), ConfError> {
    validate_resolved(cfg)?;
    let soap_radial = check_usize_count("soap.maxRadial", cfg.soap.max_radial, 1)?;
    let soap_angular = check_usize_count("soap.maxAngular", cfg.soap.max_angular, 0)?;
    let soap_vocab_len = check_usize_count("soap.speciesVocab", cfg.soap.species_vocab.len(), 0)?;
    let ace_radial = check_usize_count("ace.maxRadial", cfg.ace.max_radial, 1)?;
    let ace_angular = check_usize_count("ace.maxAngular", cfg.ace.max_angular, 0)?;
    let ace_vocab_len = check_usize_count("ace.speciesVocab", cfg.ace.species_vocab.len(), 0)?;
    let l_len = check_usize_count("steinhardt.lValues", cfg.steinhardt.l_values.len(), 1)?;
    let mut l_wire = Vec::with_capacity(cfg.steinhardt.l_values.len());
    for &l in &cfg.steinhardt.l_values {
        l_wire.push(check_l_usize(l)?);
    }
    let soap_vocab = indexed_u32("soap.speciesVocab", &cfg.soap.species_vocab)?;
    let ace_vocab = indexed_u32("ace.speciesVocab", &cfg.ace.species_vocab)?;
    let l_indexed = indexed_u32("steinhardt.lValues", &l_wire)?;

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
            s.set_max_radial(soap_radial);
            s.set_max_angular(soap_angular);
            s.set_radial_basis(unmap_radial(cfg.soap.radial_basis));
            s.set_include_l0(cfg.soap.include_l0);
            s.set_off_diagonal_sqrt2(cfg.soap.off_diagonal_sqrt2);
            s.set_center_atom_weight(cfg.soap.center_atom_weight);
            if soap_vocab_len > 0 {
                let mut list = s.reborrow().init_species_vocab(soap_vocab_len);
                for (idx, z) in soap_vocab {
                    list.set(idx, z);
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
            a.set_max_radial(ace_radial);
            a.set_max_angular(ace_angular);
            a.set_radial_basis(unmap_radial(cfg.ace.radial_basis));
            if ace_vocab_len > 0 {
                let mut list = a.reborrow().init_species_vocab(ace_vocab_len);
                for (idx, z) in ace_vocab {
                    list.set(idx, z);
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
            let mut list = st.reborrow().init_l_values(l_len);
            for (idx, l) in l_indexed {
                list.set(idx, l);
            }
        }
    }

    {
        let mut pb = root.init_pullback();
        pb.set_tikhonov_damping(cfg.pullback.damping);
        pb.set_max_cart_move_angstrom(cfg.pullback.trust_radius);
        pb.set_length_scale_angstrom(cfg.pullback.length_scale);
    }
    Ok(())
}

/// Encode [`ResolvedDescriptorConf`] into a framed binary Cap'n Proto `RgDescConfig` buffer.
pub fn to_capnp_bytes(cfg: &ResolvedDescriptorConf) -> Result<Vec<u8>, ConfError> {
    let mut msg = Builder::new_default();
    let root = msg.init_root::<descriptor_capnp::rg_desc_config::Builder<'_>>();
    write_capnp_builder(cfg, root)?;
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

    fn encode_msg(build: impl FnOnce(descriptor_capnp::rg_desc_config::Builder<'_>)) -> Vec<u8> {
        let mut msg = Builder::new_default();
        build(msg.init_root::<descriptor_capnp::rg_desc_config::Builder<'_>>());
        let mut out = Vec::new();
        serialize::write_message(&mut out, &msg).unwrap();
        out
    }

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
        assert_eq!(ace_decoded.ace.max_radial, 3);
        assert_eq!(
            build_descriptor(&ace_decoded).unwrap().schema().family,
            "ace_nu3"
        );
    }

    #[test]
    fn absent_descriptor_preserves_rust_defaults() {
        let bytes = encode_msg(|root| {
            root.init_pullback().set_tikhonov_damping(0.2);
        });
        let decoded = from_capnp_bytes(&bytes).unwrap();
        assert_eq!(decoded.family, DescriptorFamily::Soap);
        assert_eq!(decoded.soap.aggregation, Aggregation::SystemMean);
        assert_eq!(decoded.ace.max_radial, AceConfig::default().max_radial);
        assert_eq!(
            decoded.inverse_distance.eps,
            InverseDistanceConfig::default().eps
        );
        assert_eq!(decoded.steinhardt.l_values, vec![4, 6]);
        assert!(!decoded.steinhardt.averaged_qbar);
        assert_eq!(decoded.pullback.damping, 0.2);
        assert_eq!(decoded.pullback.trust_radius, 0.05);
    }

    #[test]
    fn null_child_groups_use_schema_defaults() {
        let bytes = encode_msg(|root| {
            root.init_descriptor()
                .set_family(descriptor_capnp::DescriptorFamily::AceNu3);
        });
        let decoded = from_capnp_bytes(&bytes).unwrap();
        assert_eq!(decoded.family, DescriptorFamily::AceNu3);
        assert_eq!(decoded.ace.max_radial, 6);
        assert_eq!(decoded.ace.max_angular, 4);
        assert_eq!(decoded.ace.gaussian_width, 0.35);
        assert_eq!(decoded.ace.cutoff, 4.0);
        assert_eq!(decoded.ace.aggregation, Aggregation::PerAtom);
        assert_eq!(decoded.inverse_distance.eps, 1e-12);
        assert!(decoded.inverse_distance.include_moving_frozen);
        assert_eq!(decoded.morse.alpha, 1.7);
        assert_eq!(decoded.morse.beta, 0.01);
        assert_eq!(decoded.morse.r_eq, 1.5);
        assert_eq!(decoded.steinhardt.l_values, vec![4, 6, 8]);
        assert!(decoded.steinhardt.averaged_qbar);
        assert_eq!(decoded.steinhardt.cutoff, 3.5);
        assert_eq!(decoded.steinhardt.norm_eps, 1e-12);
        assert_eq!(
            decoded.steinhardt.smoothing,
            CutoffSmoothing::ShiftedCosine { width: 0.5 }
        );
        assert_eq!(decoded.soap.cutoff, 4.0);
        assert_eq!(decoded.soap.max_radial, 6);
        assert_eq!(decoded.soap.aggregation, Aggregation::PerAtom);
    }

    #[test]
    fn explicit_values_override_defaults() {
        let bytes = encode_msg(|root| {
            let mut d = root.init_descriptor();
            d.set_family(descriptor_capnp::DescriptorFamily::Steinhardt);
            d.set_aggregation(descriptor_capnp::AggregationKind::SystemSum);
            let mut st = d.init_steinhardt();
            st.set_cutoff_angstrom(2.5);
            st.set_averaged_qbar(false);
            st.set_norm_eps(1e-8);
            let mut ls = st.init_l_values(2);
            ls.set(0, 6);
            ls.set(1, 4);
        });
        let decoded = from_capnp_bytes(&bytes).unwrap();
        assert_eq!(decoded.steinhardt.cutoff, 2.5);
        assert!(!decoded.steinhardt.averaged_qbar);
        assert_eq!(decoded.steinhardt.norm_eps, 1e-8);
        assert_eq!(decoded.steinhardt.l_values, vec![6, 4]);
        assert_eq!(decoded.steinhardt.aggregation, Aggregation::SystemSum);
        assert_eq!(decoded.soap.aggregation, Aggregation::SystemSum);
    }

    #[test]
    fn out_of_range_rejects_whole_message() {
        let nan_cut = encode_msg(|root| {
            let mut d = root.init_descriptor();
            d.reborrow().init_soap().set_cutoff_angstrom(f64::NAN);
            d.init_ace().set_max_radial(4);
        });
        assert!(matches!(
            from_capnp_bytes(&nan_cut),
            Err(ConfError::Validation(_))
        ));

        let zero_n = encode_msg(|root| {
            root.init_descriptor().init_soap().set_max_radial(0);
        });
        let err = from_capnp_bytes(&zero_n).unwrap_err();
        assert!(err.to_string().contains("maxRadial"), "{err}");

        let neg_w = encode_msg(|root| {
            root.init_descriptor()
                .init_soap()
                .set_center_atom_weight(-0.25);
        });
        assert!(from_capnp_bytes(&neg_w).is_err());

        let inf_g = encode_msg(|root| {
            root.init_descriptor()
                .init_soap()
                .set_gaussian_width_angstrom(f64::INFINITY);
        });
        assert!(from_capnp_bytes(&inf_g).is_err());

        let neg_eps = encode_msg(|root| {
            root.init_descriptor().init_pair().set_eps(-1.0);
        });
        assert!(from_capnp_bytes(&neg_eps).is_err());

        let zero_alpha = encode_msg(|root| {
            root.init_descriptor().init_pair().set_morse_alpha(0.0);
        });
        assert!(from_capnp_bytes(&zero_alpha).is_err());

        let neg_width = encode_msg(|root| {
            root.init_descriptor()
                .init_steinhardt()
                .set_smoothing_width_angstrom(-0.1);
        });
        assert!(from_capnp_bytes(&neg_width).is_err());

        let inf_len = encode_msg(|root| {
            root.init_pullback()
                .set_length_scale_angstrom(f64::NEG_INFINITY);
        });
        assert!(from_capnp_bytes(&inf_len).is_err());

        let empty_l = encode_msg(|root| {
            root.init_descriptor().init_steinhardt().init_l_values(0);
        });
        assert!(from_capnp_bytes(&empty_l).is_err());

        let huge_l = encode_msg(|root| {
            let mut st = root.init_descriptor().init_steinhardt();
            let mut ls = st.reborrow().init_l_values(1);
            ls.set(0, u32::MAX);
        });
        assert!(from_capnp_bytes(&huge_l).is_err());

        let order = encode_msg(|root| {
            let mut d = root.init_descriptor();
            d.set_family(descriptor_capnp::DescriptorFamily::AceNu3);
            d.init_ace().set_correlation_order(2);
        });
        assert!(from_capnp_bytes(&order).is_err());

        let voronoi = encode_msg(|root| {
            root.init_descriptor()
                .init_steinhardt()
                .set_voronoi_weighted(true);
        });
        assert!(from_capnp_bytes(&voronoi).is_err());

        let auto = encode_msg(|root| {
            let mut s = root.init_descriptor().init_soap();
            s.set_auto_scale_from_rnn(true);
            s.set_auto_cutoff_factor(0.0);
        });
        assert!(from_capnp_bytes(&auto).is_err());
    }

    #[test]
    fn unknown_enum_discriminant_is_not_in_schema() {
        let soap = encode_msg(|root| {
            root.init_descriptor()
                .set_family(descriptor_capnp::DescriptorFamily::Soap);
        });
        let ace = encode_msg(|root| {
            root.init_descriptor()
                .set_family(descriptor_capnp::DescriptorFamily::AceNu3);
        });
        assert_eq!(soap.len(), ace.len());
        let diffs: Vec<usize> = soap
            .iter()
            .zip(ace.iter())
            .enumerate()
            .filter_map(|(i, (a, b))| (a != b).then_some(i))
            .collect();
        assert_eq!(diffs.len(), 1, "family discriminant should be one byte");
        let mut bad = soap.clone();
        bad[diffs[0]] = 99;
        assert!(matches!(
            from_capnp_bytes(&bad),
            Err(ConfError::NotInSchema(_))
        ));
    }

    #[test]
    fn encode_rejects_narrowing_without_writing() {
        let mut cfg = ResolvedDescriptorConf::default();
        cfg.soap.max_radial = (u32::MAX as usize).saturating_add(1);
        let mut msg = Builder::new_default();
        let root = msg.init_root::<descriptor_capnp::rg_desc_config::Builder<'_>>();
        let err = write_capnp_builder(&cfg, root).unwrap_err();
        assert!(err.to_string().contains("u32"), "{err}");
        let reader = msg
            .get_root_as_reader::<descriptor_capnp::rg_desc_config::Reader<'_>>()
            .unwrap();
        assert!(!reader.has_descriptor());
        assert!(!reader.has_pullback());

        cfg.soap.max_radial = 6;
        cfg.steinhardt.l_values = vec![usize::MAX];
        assert!(to_capnp_bytes(&cfg).is_err());

        cfg.steinhardt.l_values = vec![4, 6];
        cfg.soap.cutoff = f64::NAN;
        let mut msg = Builder::new_default();
        let root = msg.init_root::<descriptor_capnp::rg_desc_config::Builder<'_>>();
        assert!(write_capnp_builder(&cfg, root).is_err());
        let reader = msg
            .get_root_as_reader::<descriptor_capnp::rg_desc_config::Reader<'_>>()
            .unwrap();
        assert!(!reader.has_descriptor());
    }

    #[test]
    fn length_to_angstrom_rejects_non_finite_and_negative() {
        assert!((length_to_angstrom(1.0, "bohr").unwrap() - 0.529_177_210_903).abs() < 1e-15);
        assert!(length_to_angstrom(f64::NAN, "angstrom").is_err());
        assert!(length_to_angstrom(f64::INFINITY, "nm").is_err());
        assert!(length_to_angstrom(-1.0, "bohr").is_err());
        assert!(length_to_angstrom(1.0, "furlong").is_err());
    }
}
