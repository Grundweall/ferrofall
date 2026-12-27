//! Time integration coefficients. The integration variable is time in Newtonian runs and the
//! scale factor in comoving ones; either way kicks and drifts are exact integrals over a step.

use crate::scenario::cosmology::Cosmology;

#[derive(Clone, Copy, Debug)]
pub enum Clock {
    Newton { dt: f64 },
    Comoving { cosmo: Cosmology },
}

impl Clock {
    /// End of the step that starts at `now`, with the default step length multiplied by `scale`.
    pub fn next(&self, now: f64, scale: f64) -> f64 {
        match self {
            Self::Newton { dt } => now + dt * scale,
            Self::Comoving { cosmo } => {
                let next = cosmo.next_scale_factor(now, scale);
                // Stop over at the present day instead of stepping across it.
                if now < 1.0 && next > 1.0 { 1.0 } else { next }
            }
        }
    }

    pub fn kick(&self, from: f64, to: f64) -> f64 {
        match self {
            Self::Newton { .. } => to - from,
            Self::Comoving { .. } if from == to => 0.0,
            Self::Comoving { cosmo } => cosmo.kick(from, to),
        }
    }

    pub fn drift(&self, from: f64, to: f64) -> f64 {
        match self {
            Self::Newton { .. } => to - from,
            Self::Comoving { cosmo } => cosmo.drift(from, to),
        }
    }

    /// Coefficient of the linear outward acceleration that cancels the mean density.
    pub fn background(&self) -> f64 {
        match self {
            Self::Newton { .. } => 0.0,
            Self::Comoving { cosmo } => 0.5 * cosmo.omega_m,
        }
    }
}
