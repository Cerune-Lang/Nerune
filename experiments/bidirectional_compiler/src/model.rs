//! Common neural network model representation (scalar-output 1-hidden-layer ReLU MLP).
//! Shared between ML-library-trained models (imported from Python) and compiler-generated models.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReLUMLP {
    pub d_in: usize,
    pub hidden_dim: usize,
    /// Row-major hidden input weights, length == hidden_dim * d_in.
    pub w1: Vec<f64>,
    /// Hidden biases, length == hidden_dim.
    pub b1: Vec<f64>,
    /// Output weights for scalar output, length == hidden_dim.
    pub w2: Vec<f64>,
    /// Output scalar bias.
    pub b2: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightDiffSummary {
    pub same_shape: bool,
    pub l2_norm_diff: f64,
    pub max_abs_diff: f64,
    pub changed_param_count: usize,
    pub total_param_count: usize,
    pub delta_w1: Option<Vec<f64>>,
    pub delta_b1: Option<Vec<f64>>,
    pub delta_w2: Option<Vec<f64>>,
    pub delta_b2: f64,
}

impl ReLUMLP {
    pub fn total_params(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + 1
    }

    pub fn forward_one(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.d_in);
        let mut out = self.b2;
        for i in 0..self.hidden_dim {
            let base = i * self.d_in;
            let mut pre = self.b1[i];
            for j in 0..self.d_in {
                pre += self.w1[base + j] * x[j];
            }
            if pre > 0.0 {
                out += self.w2[i] * pre;
            }
        }
        out
    }

    pub fn row_l1_norm(&self, row: usize) -> f64 {
        let base = row * self.d_in;
        self.w1[base..base + self.d_in]
            .iter()
            .map(|v| v.abs())
            .sum()
    }

    pub fn row_l2_norm(&self, row: usize) -> f64 {
        let base = row * self.d_in;
        self.w1[base..base + self.d_in]
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt()
    }

    pub fn diff_against(&self, other: &Self) -> WeightDiffSummary {
        let total = other.total_params();
        if self.d_in != other.d_in || self.hidden_dim != other.hidden_dim {
            return WeightDiffSummary {
                same_shape: false,
                l2_norm_diff: f64::NAN,
                max_abs_diff: f64::NAN,
                changed_param_count: total,
                total_param_count: total,
                delta_w1: None,
                delta_b1: None,
                delta_w2: None,
                delta_b2: other.b2 - self.b2,
            };
        }
        let dw1: Vec<f64> = other.w1.iter().zip(&self.w1).map(|(a, b)| a - b).collect();
        let db1: Vec<f64> = other.b1.iter().zip(&self.b1).map(|(a, b)| a - b).collect();
        let dw2: Vec<f64> = other.w2.iter().zip(&self.w2).map(|(a, b)| a - b).collect();
        let db2 = other.b2 - self.b2;

        let mut sq = db2 * db2;
        let mut max_d = db2.abs();
        let mut changed = usize::from(db2 != 0.0);
        for d in dw1.iter().chain(&db1).chain(&dw2) {
            let a = d.abs();
            sq += a * a;
            if a > max_d {
                max_d = a;
            }
            if *d != 0.0 {
                changed += 1;
            }
        }
        WeightDiffSummary {
            same_shape: true,
            l2_norm_diff: sq.sqrt(),
            max_abs_diff: max_d,
            changed_param_count: changed,
            total_param_count: total,
            delta_w1: Some(dw1),
            delta_b1: Some(db1),
            delta_w2: Some(dw2),
            delta_b2: db2,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ExportedPythonModelFixture {
    pub name: String,
    pub origin: String,
    pub seed: u64,
    pub d_in: usize,
    pub hidden_dim: usize,
    pub w1: Vec<f64>,
    pub b1: Vec<f64>,
    pub w2: Vec<f64>,
    pub b2: f64,
}

impl ExportedPythonModelFixture {
    pub fn into_model(self) -> ReLUMLP {
        ReLUMLP {
            d_in: self.d_in,
            hidden_dim: self.hidden_dim,
            w1: self.w1,
            b1: self.b1,
            w2: self.w2,
            b2: self.b2,
        }
    }
}
