//! Input validation of the GLM builder: family/link compatibility follows the
//! `links` lists of statsmodels (`isinstance` checks), plus argument checks.

use ferrometrics::genmod::{Family, Glm, Link};
use nalgebra::{DMatrix, DVector};

fn model(family: Family) -> Glm {
    let x = DMatrix::from_row_slice(4, 2, &[1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0]);
    Glm::new(DVector::from_vec(vec![0.2, 0.5, 0.5, 0.8]), x, family).unwrap()
}

#[test]
fn power_links_follow_statsmodels_class_rules() {
    // Poisson allows Log, Identity and Sqrt but not a generic Power(0.5).
    assert!(model(Family::Poisson).link(Link::Sqrt).is_ok());
    assert!(model(Family::Poisson).link(Link::Power(0.5)).is_err());
    // Gamma has no Sqrt link.
    assert!(model(Family::Gamma).link(Link::Sqrt).is_err());
    // NegativeBinomial and Tweedie accept any Power, and cloglog / the nbinom link.
    for fam in [Family::negative_binomial(0.5), Family::tweedie(1.5)] {
        assert!(model(fam).link(Link::Power(0.3)).is_ok());
        assert!(model(fam).link(Link::InverseSquared).is_ok());
        assert!(model(fam).link(Link::Logit).is_err());
    }
    assert!(
        model(Family::negative_binomial(0.5))
            .link(Link::CLogLog)
            .is_ok()
    );
    assert!(
        model(Family::negative_binomial(0.5))
            .link(Link::NegativeBinomial(0.5))
            .is_ok()
    );
    assert!(model(Family::tweedie(1.5)).link(Link::CLogLog).is_err());
    // InverseGaussian default and allowed links.
    assert!(
        model(Family::InverseGaussian)
            .link(Link::InverseSquared)
            .is_ok()
    );
    assert!(model(Family::InverseGaussian).link(Link::Sqrt).is_err());
    // Binomial accepts the CDF and complementary log-log links.
    for link in [
        Link::Cauchy,
        Link::CLogLog,
        Link::LogLog,
        Link::LogC,
        Link::Probit,
    ] {
        assert!(model(Family::Binomial).link(link).is_ok(), "{link:?}");
    }
}

#[test]
fn default_links() {
    assert_eq!(Family::InverseGaussian.default_link(), Link::InverseSquared);
    assert_eq!(
        Family::negative_binomial_default().default_link(),
        Link::Log
    );
    assert_eq!(Family::tweedie(1.5).default_link(), Link::Log);
    assert_eq!(
        Family::negative_binomial_default(),
        Family::NegativeBinomial { alpha: 1.0 }
    );
}

#[test]
fn rejects_invalid_family_parameters() {
    let x = DMatrix::from_element(3, 1, 1.0);
    let y = DVector::from_vec(vec![1.0, 2.0, 3.0]);
    assert!(Glm::new(y.clone(), x.clone(), Family::negative_binomial(0.0)).is_err());
    assert!(Glm::new(y.clone(), x.clone(), Family::negative_binomial(-1.0)).is_err());
    // statsmodels: eql=True needs 1 <= var_power <= 2.
    assert!(Glm::new(y.clone(), x.clone(), Family::tweedie_eql(2.5)).is_err());
    assert!(Glm::new(y.clone(), x.clone(), Family::tweedie(2.5)).is_ok());
    assert!(Glm::new(y, x, Family::tweedie(f64::NAN)).is_err());
}

#[test]
fn rejects_invalid_responses() {
    let x = DMatrix::from_element(3, 1, 1.0);
    let zero = DVector::from_vec(vec![0.0, 1.0, 2.0]);
    assert!(Glm::new(zero.clone(), x.clone(), Family::InverseGaussian).is_err());
    assert!(Glm::new(zero.clone(), x.clone(), Family::negative_binomial(1.0)).is_ok());
    assert!(Glm::new(zero.clone(), x.clone(), Family::tweedie(1.5)).is_ok());
    assert!(Glm::new(zero, x, Family::tweedie(2.0)).is_err());
}

#[test]
fn exposure_needs_log_link_and_positive_values() {
    let expo = DVector::from_vec(vec![1.0, 2.0, 1.0, 2.0]);
    let bad = model(Family::Poisson)
        .link(Link::Identity)
        .unwrap()
        .exposure(&expo)
        .unwrap();
    assert!(bad.fit().is_err());
    assert!(
        model(Family::Poisson)
            .exposure(&expo)
            .unwrap()
            .fit()
            .is_ok()
    );
    let zero = DVector::from_vec(vec![1.0, 0.0, 1.0, 2.0]);
    assert!(model(Family::Poisson).exposure(&zero).is_err());
}

#[test]
fn rejects_bad_weights_and_options() {
    let short = DVector::from_vec(vec![1.0, 2.0]);
    assert!(model(Family::Poisson).freq_weights(short.clone()).is_err());
    assert!(model(Family::Poisson).var_weights(short).is_err());
    let neg = DVector::from_vec(vec![1.0, -1.0, 1.0, 1.0]);
    assert!(model(Family::Poisson).var_weights(neg).is_err());
    use ferrometrics::genmod::{FitOptions, Scale};
    let bad_scale = FitOptions::new().scale(Scale::Fixed(0.0));
    assert!(model(Family::Gamma).fit_with(&bad_scale).is_err());
}
