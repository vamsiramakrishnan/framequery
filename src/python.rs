use crate::Batch;
use pyo3::prelude::*;

#[pyfunction(name = "plan_batches")]
fn plan(py: Python<'_>, requests: Vec<Vec<usize>>, batch_size: usize) -> PyResult<Vec<Batch>> {
    Ok(py.detach(move || crate::plan_batches(&requests, batch_size))?)
}
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plan, m)?)?;
    m.add_function(wrap_pyfunction!(probe_waves, m)?)?;
    m.add_function(wrap_pyfunction!(sequences, m)?)?;
    m.add_function(wrap_pyfunction!(fingerprint, m)?)?;
    m.add_function(wrap_pyfunction!(resolve, m)?)?;
    m.add_class::<PyBuilder>()?;
    m.add_class::<PyIndex>()?;
    m.add_class::<PyAppearance>()?;
    m.add_class::<PyPyramid>()?;
    m.add_class::<PyBounds>()?;
    crate::online::register(m)?;
    Ok(())
}
use crate::{Builder, Change, Fingerprint, Index, Query, Rect};
use pyo3::exceptions::PyValueError;
use std::path::PathBuf;
use std::sync::Arc;

fn digest(bytes: &[u8]) -> PyResult<Fingerprint> {
    bytes
        .try_into()
        .map_err(|_| PyValueError::new_err("expected 32 bytes of SHA-256"))
}
#[pyfunction]
fn fingerprint(py: Python<'_>, path: PathBuf) -> PyResult<Vec<u8>> {
    Ok(py.detach(move || crate::fingerprint(path))?.to_vec())
}
#[pyclass(name = "IndexBuilder", module = "framequery._native")]
struct PyBuilder {
    inner: Option<Builder>,
}
#[pymethods]
impl PyBuilder {
    #[new]
    fn new(source: &[u8], size: (u32, u32), tile: (u32, u32)) -> PyResult<Self> {
        Ok(Self {
            inner: Some(Builder::new(
                digest(source)?,
                size.0,
                size.1,
                tile.0,
                tile.1,
            )?),
        })
    }
    fn push(
        &mut self,
        py: Python<'_>,
        pts: f64,
        key: bool,
        luma: &[u8],
        stride: usize,
    ) -> PyResult<()> {
        let b = self
            .inner
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("builder finished"))?;
        Ok(py.detach(move || b.push(pts, key, luma, stride))?)
    }
    fn finish(&mut self) -> PyResult<PyIndex> {
        let b = self
            .inner
            .take()
            .ok_or_else(|| PyValueError::new_err("builder finished"))?;
        Ok(PyIndex(Arc::new(b.finish()?)))
    }
}
#[pyclass(name = "Index", frozen, module = "framequery._native")]
struct PyIndex(Arc<Index>);
#[pymethods]
impl PyIndex {
    #[staticmethod]
    fn load(py: Python<'_>, path: PathBuf, source: &[u8]) -> PyResult<Self> {
        let sha = digest(source)?;
        Ok(Self(Arc::new(py.detach(move || Index::load(path, sha))?)))
    }
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        Ok(py.detach(move || self.0.save(path))?)
    }
    #[getter]
    fn size(&self) -> (u32, u32) {
        self.0.size()
    }
    #[getter]
    fn tile(&self) -> (u32, u32) {
        self.0.tile()
    }
    #[getter]
    fn timestamps(&self) -> Vec<f64> {
        self.0.timestamps().to_vec()
    }
    #[getter]
    fn keyframes(&self) -> Vec<usize> {
        self.0.keyframes().collect()
    }
    fn __len__(&self) -> usize {
        self.0.timestamps().len()
    }
    #[pyo3(signature=(time=None, region=None, change=None))]
    fn select(
        &self,
        py: Python<'_>,
        time: Option<(f64, f64)>,
        region: Option<Rect>,
        change: Option<(u32, u32)>,
    ) -> PyResult<Vec<usize>> {
        let q = Query {
            time,
            region,
            change: change.map(|(n, d)| Change::new(n, d)).transpose()?,
        };
        py.detach(move || self.0.select(&q))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[pyfunction]
#[pyo3(signature=(has_snapshot, index=None, time=None, region=None, change=None))]
fn resolve(
    py: Python<'_>,
    has_snapshot: bool,
    index: Option<PyRef<'_, PyIndex>>,
    time: Option<(f64, f64)>,
    region: Option<Rect>,
    change: Option<(u32, u32)>,
) -> PyResult<(&'static str, Option<Vec<usize>>)> {
    use crate::PhysicalPlan::*;
    let index = index.map(|i| Arc::clone(&i.0));
    let q = Query {
        time,
        region,
        change: change.map(|(n, d)| Change::new(n, d)).transpose()?,
    };
    let plan = py
        .detach(move || crate::plan_query(&q, index.as_deref(), has_snapshot))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(match plan {
        Scan => ("scan", None),
        NeedIndex => ("need_index", None),
        Empty => ("empty", Some(Vec::new())),
        Gather(ids) => ("indexed", Some(ids)),
        Snapshot(mask) => ("snapshot", mask),
    })
}

use pyo3::pybacked::PyBackedBytes;
#[pyclass(name = "AppearanceIndex", frozen, module = "framequery._native")]
struct PyAppearance(crate::appearance::AppearanceIndex<PyBackedBytes>);

#[pymethods]
impl PyAppearance {
    #[new]
    fn new(py: Python<'_>, pixels: PyBackedBytes, stride: usize) -> PyResult<Self> {
        Ok(Self(
            py.detach(move || crate::appearance::AppearanceIndex::new(pixels, stride))
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        ))
    }

    /// Return sorted (sum of absolute RGB differences, frame ID) pairs, and verification count.
    #[pyo3(signature=(query, k=1, radius=0, *, scan=false))]
    fn nearest(
        &self,
        py: Python<'_>,
        query: usize,
        k: usize,
        radius: usize,
        scan: bool,
    ) -> PyResult<(Vec<(u32, usize)>, usize)> {
        let result = py
            .detach(|| {
                if scan {
                    self.0.scan(query, k, radius)
                } else {
                    self.0.nearest(query, k, radius)
                }
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((result.hits, result.verified))
    }
}

#[pyclass(name = "PyramidIndex", frozen, module = "framequery._native")]
struct PyPyramid(crate::pyramid::PyramidIndex<PyBackedBytes>);

#[pymethods]
impl PyPyramid {
    #[new]
    fn new(py: Python<'_>, pixels: PyBackedBytes, width: usize, height: usize) -> PyResult<Self> {
        py.detach(move || crate::pyramid::PyramidIndex::new(pixels, width, height))
            .map(Self)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
    #[getter]
    fn index_bytes(&self) -> usize {
        self.0.index_bytes()
    }

    /// Sorted (RGB distance, display index) pairs and count of pixel checks.
    #[pyo3(signature=(query, k=1, radius=0, *, scan=false))]
    fn nearest(
        &self,
        py: Python<'_>,
        query: usize,
        k: usize,
        radius: usize,
        scan: bool,
    ) -> PyResult<(Vec<(u32, usize)>, usize)> {
        let result = py
            .detach(|| {
                if scan {
                    self.0.scan(query, k, radius)
                } else {
                    self.0.nearest(query, k, radius)
                }
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((result.hits, result.verified))
    }
}

#[pyclass(name = "PyramidBounds", frozen, module = "framequery._native")]
struct PyBounds(crate::pyramid::PyramidBounds);

#[pymethods]
impl PyBounds {
    #[staticmethod]
    fn encode(py: Python<'_>, pixels: &[u8], width: usize, height: usize) -> PyResult<Vec<u8>> {
        py.detach(|| crate::pyramid::PyramidBounds::encode(pixels, width, height))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[new]
    fn new(py: Python<'_>, encoded: &[u8], width: usize, height: usize) -> PyResult<Self> {
        py.detach(|| crate::pyramid::PyramidBounds::new(encoded, width, height))
            .map(Self)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[getter]
    fn index_bytes(&self) -> usize {
        self.0.index_bytes()
    }

    /// Sorted (lower bound, frame ID) pairs strictly below (limit, tie_id).
    fn candidates(
        &self,
        py: Python<'_>,
        query: usize,
        radius: usize,
        limit: u32,
        tie_id: usize,
    ) -> PyResult<Vec<(u32, usize)>> {
        py.detach(|| self.0.candidates(query, radius, (limit, tie_id)))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[staticmethod]
    #[pyo3(signature=(pixels, stride, horizon, skip=0))]
    fn band(
        py: Python<'_>,
        pixels: &[u8],
        stride: usize,
        horizon: usize,
        skip: usize,
    ) -> PyResult<Vec<u8>> {
        py.detach(|| crate::pyramid::PyramidBounds::band(pixels, stride, horizon, skip))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[staticmethod]
    fn distances(py: Python<'_>, query: &[u8], pixels: &[u8]) -> PyResult<Vec<u32>> {
        py.detach(|| crate::pyramid::PyramidBounds::distances(query, pixels))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[pyfunction]
#[pyo3(signature=(windows, priorities=None))]
fn probe_waves(
    py: Python<'_>,
    windows: Vec<Vec<usize>>,
    priorities: Option<std::collections::HashMap<usize, f64>>,
) -> PyResult<crate::optimizer::ProbeWaves> {
    py.detach(move || crate::optimizer::probe_waves(&windows, priorities.as_ref()))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn sequences(py: Python<'_>, stages: Vec<Vec<usize>>, max_gap: usize) -> PyResult<Vec<Vec<usize>>> {
    py.detach(move || crate::optimizer::sequences(&stages, max_gap))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}
