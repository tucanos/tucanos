use std::fmt::Debug;
use std::ops::Index;

use rayon::prelude::{IndexedParallelIterator, IntoParallelRefIterator};

/// Sorted keys with one value per key.
///
/// Lookups are done by binary search on `keys`, while iteration over the keys
/// and values touches memory sequentially. When the values are dense indices
/// (as for the mesh edge and face connectivities), the value of a key is its
/// position in the sorted `keys` array.
#[derive(Debug, Clone)]
pub struct SortedMap<K, V> {
    keys: Vec<K>,
    values: Vec<V>,
}

impl<K, V> Default for SortedMap<K, V> {
    fn default() -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
        }
    }
}

impl<K, V> SortedMap<K, V> {
    /// Number of keys
    #[must_use]
    pub const fn len(&self) -> usize {
        self.keys.len()
    }

    /// Check if the map is empty
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Iterator over the sorted keys
    pub fn keys(&self) -> std::slice::Iter<'_, K> {
        self.keys.iter()
    }

    /// Iterator over the values
    pub fn values(&self) -> std::slice::Iter<'_, V> {
        self.values.iter()
    }

    /// Mutable iterator over the values
    pub fn values_mut(&mut self) -> std::slice::IterMut<'_, V> {
        self.values.iter_mut()
    }

    /// Iterator over `(key, value)` pairs
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&K, &V)> + '_ {
        self.keys.iter().zip(&self.values)
    }
}

impl<K: Ord, V> SortedMap<K, V> {
    /// Create a map from sorted keys and their values.
    ///
    /// # Panics
    ///
    /// Panics if `keys` and `values` have different lengths or if `keys` is
    /// not strictly sorted.
    #[must_use]
    pub fn from_sorted(keys: Vec<K>, values: Vec<V>) -> Self {
        assert_eq!(keys.len(), values.len());
        assert!(keys.windows(2).all(|w| w[0] < w[1]));
        Self { keys, values }
    }

    /// Get the value associated with `key`
    #[must_use]
    pub fn get(&self, key: &K) -> Option<&V> {
        self.keys.binary_search(key).ok().map(|i| &self.values[i])
    }

    /// Check if the map contains `key`
    #[must_use]
    pub fn contains_key(&self, key: &K) -> bool {
        self.keys.binary_search(key).is_ok()
    }
}

impl<K: Sync, V: Sync> SortedMap<K, V> {
    /// Parallel iterator over `(key, value)` pairs
    #[must_use]
    pub fn par_iter(&self) -> impl IndexedParallelIterator<Item = (&K, &V)> + '_ {
        self.keys.par_iter().zip(self.values.par_iter())
    }
}

impl<K: Ord + Debug, V> Index<&K> for SortedMap<K, V> {
    type Output = V;

    fn index(&self, key: &K) -> &Self::Output {
        self.get(key)
            .unwrap_or_else(|| panic!("key {key:?} not found"))
    }
}

impl<'a, K, V> IntoIterator for &'a SortedMap<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = std::iter::Zip<std::slice::Iter<'a, K>, std::slice::Iter<'a, V>>;

    fn into_iter(self) -> Self::IntoIter {
        self.keys.iter().zip(&self.values)
    }
}

impl<K, V> IntoIterator for SortedMap<K, V> {
    type Item = (K, V);
    type IntoIter = std::iter::Zip<std::vec::IntoIter<K>, std::vec::IntoIter<V>>;

    fn into_iter(self) -> Self::IntoIter {
        self.keys.into_iter().zip(self.values)
    }
}

/// Sorted keys with a dense index for each key.
///
/// The value of a key is its position in the sorted `keys` array, so unlike
/// [`SortedMap`] no separate values array is stored.
#[derive(Debug, Clone)]
pub struct DenseSortedMap<K> {
    keys: Vec<K>,
}

impl<K> Default for DenseSortedMap<K> {
    fn default() -> Self {
        Self { keys: Vec::new() }
    }
}

impl<K> DenseSortedMap<K> {
    /// Number of keys
    #[must_use]
    pub const fn len(&self) -> usize {
        self.keys.len()
    }

    /// Check if the map is empty
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Iterator over the sorted keys
    pub fn keys(&self) -> std::slice::Iter<'_, K> {
        self.keys.iter()
    }

    /// Iterator over `(key, index)` pairs
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&K, usize)> + '_ {
        self.keys.iter().zip(0..self.keys.len())
    }
}

impl<K: Ord> DenseSortedMap<K> {
    /// Create a map from sorted keys.
    ///
    /// # Panics
    ///
    /// Panics if `keys` is not strictly sorted.
    #[must_use]
    pub fn from_sorted(keys: Vec<K>) -> Self {
        assert!(keys.windows(2).all(|w| w[0] < w[1]));
        Self { keys }
    }

    /// Get the dense index associated with `key`
    #[must_use]
    pub fn get(&self, key: &K) -> Option<usize> {
        self.keys.binary_search(key).ok()
    }

    /// Check if the map contains `key`
    #[must_use]
    pub fn contains_key(&self, key: &K) -> bool {
        self.keys.binary_search(key).is_ok()
    }
}

impl<K: Sync> DenseSortedMap<K> {
    /// Parallel iterator over `(key, index)` pairs
    #[must_use]
    pub fn par_iter(&self) -> impl IndexedParallelIterator<Item = (&K, usize)> + '_ {
        self.keys.par_iter().zip(0..self.keys.len())
    }
}

impl<'a, K> IntoIterator for &'a DenseSortedMap<K> {
    type Item = (&'a K, usize);
    type IntoIter = std::iter::Zip<std::slice::Iter<'a, K>, std::ops::Range<usize>>;

    fn into_iter(self) -> Self::IntoIter {
        self.keys.iter().zip(0..self.keys.len())
    }
}

impl<K> IntoIterator for DenseSortedMap<K> {
    type Item = (K, usize);
    type IntoIter = std::iter::Zip<std::vec::IntoIter<K>, std::ops::Range<usize>>;

    fn into_iter(self) -> Self::IntoIter {
        let n = self.keys.len();
        self.keys.into_iter().zip(0..n)
    }
}
