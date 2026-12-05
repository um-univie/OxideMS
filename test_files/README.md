# Test fixtures

Both files are taken from MSnLib, the MSn spectral library of Brungs et al.
(MassIVE dataset MSV000094528):

- `test1.mgf`: two MS3 spectra (Glaucine and Tetramethylkaempferol).
- `msnlib_sample.mgf`: every 1,200th spectrum (501 spectra) of a 600,566-spectrum
  MSnLib export.

Larger local-only fixtures (such as `test2.mgf`, the full export) are git-ignored;
tests that need them are marked `#[ignore]`.
