//! Compound classification from predicted molecular fingerprints, following the
//! approach of CANOPUS (Dührkop et al., Nat. Biotechnol. 39, 462–471, 2021).
//!
//! Predicts ClassyFire taxonomic chemical classifications (Kingdom, Superclass, Class, Subclass)
//! directly from predicted molecular fingerprint probability vectors.

pub mod classifier;
pub mod ontology;

pub use classifier::{ClassyFireHit, CompoundClassification, CompoundClassifier};
pub use ontology::{
    CLASSYFIRE_TAXONOMY, ClassyFireNode, TaxonomyLevel, find_node_by_chemont_id, get_children_of,
};
