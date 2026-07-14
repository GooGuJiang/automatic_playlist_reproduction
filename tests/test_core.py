import numpy as np

from autodj_repro.features import key_mode_embedding, tempo_embedding
from autodj_repro.sequencing import ham1, ham2, path_cost


def test_key_embedding_equal_distances():
    c_major = key_mode_embedding(0, "major")
    g_major = key_mode_embedding(7, "major")
    a_minor = key_mode_embedding(9, "minor")
    assert np.isclose(np.linalg.norm(c_major - g_major), np.linalg.norm(c_major - a_minor))


def test_octave_invariant_tempo():
    assert np.allclose(tempo_embedding(60, True), tempo_embedding(120, True))


def test_ham_algorithms_visit_every_vertex():
    d = np.asarray(
        [
            [0.0, 1.0, 4.0, 5.0],
            [1.0, 0.0, 1.0, 4.0],
            [4.0, 1.0, 0.0, 1.0],
            [5.0, 4.0, 1.0, 0.0],
        ]
    )
    one = ham1(d, 0)
    two = ham2(d, 0)
    assert sorted(one) == [0, 1, 2, 3]
    assert sorted(two) == [0, 1, 2, 3]
    assert path_cost(two, d) <= 7.0
