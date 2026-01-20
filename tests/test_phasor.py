"""Tests for complex phasor data handling."""

import numpy as np
import pytest
import torch

from src.data.phasor import (
    ComplexPhasor,
    PhasorData,
    create_synthetic_phasor_data,
)


class TestComplexPhasor:
    """Tests for ComplexPhasor class."""

    def test_to_complex(self):
        """Test conversion to complex number."""
        phasor = ComplexPhasor(magnitude=1.0, angle=np.pi / 4)
        z = phasor.to_complex()

        expected_real = np.cos(np.pi / 4)
        expected_imag = np.sin(np.pi / 4)

        assert np.isclose(np.real(z), expected_real)
        assert np.isclose(np.imag(z), expected_imag)

    def test_to_rectangular(self):
        """Test conversion to rectangular form."""
        phasor = ComplexPhasor(magnitude=2.0, angle=np.pi / 3)
        real, imag = phasor.to_rectangular()

        assert np.isclose(real, 2.0 * np.cos(np.pi / 3))
        assert np.isclose(imag, 2.0 * np.sin(np.pi / 3))

    def test_from_complex(self):
        """Test creation from complex number."""
        z = 3 + 4j
        phasor = ComplexPhasor.from_complex(z)

        assert np.isclose(phasor.magnitude, 5.0)
        assert np.isclose(phasor.angle, np.arctan2(4, 3))

    def test_from_rectangular(self):
        """Test creation from rectangular coordinates."""
        phasor = ComplexPhasor.from_rectangular(3.0, 4.0)

        assert np.isclose(phasor.magnitude, 5.0)
        assert np.isclose(phasor.angle, np.arctan2(4, 3))

    def test_batch_operations(self):
        """Test batch phasor operations."""
        magnitudes = np.array([1.0, 2.0, 3.0])
        angles = np.array([0, np.pi / 2, np.pi])
        phasor = ComplexPhasor(magnitude=magnitudes, angle=angles)

        z = phasor.to_complex()

        assert np.isclose(z[0], 1.0)
        assert np.isclose(z[1], 2.0j)
        assert np.isclose(z[2], -3.0)


class TestPhasorData:
    """Tests for PhasorData class."""

    def test_init(self):
        """Test initialization."""
        phasor_data = PhasorData(n_pmus=4, features_per_pmu=12)

        assert phasor_data.n_pmus == 4
        assert phasor_data.features_per_pmu == 12
        assert phasor_data.total_complex_features == 48

    def test_to_amplitude_encoding(self):
        """Test amplitude encoding preparation."""
        phasor_data = PhasorData(n_pmus=2, features_per_pmu=4)

        # Create sample complex data
        complex_data = np.array([
            [1 + 1j, 2 + 0j, 0 + 1j, 1 + 2j, 1 + 0j, 0 + 2j, 2 + 1j, 1 + 1j],
            [2 + 0j, 1 + 1j, 0 + 2j, 1 + 0j, 2 + 1j, 1 + 2j, 0 + 1j, 2 + 2j],
        ])

        encoded = phasor_data.to_amplitude_encoding(complex_data, normalize=True)

        # Check normalization
        norms = np.sqrt(np.sum(np.abs(encoded) ** 2, axis=-1))
        assert np.allclose(norms, 1.0)

    def test_partition_by_pmu(self):
        """Test partitioning by PMU."""
        phasor_data = PhasorData(n_pmus=4, features_per_pmu=12)

        # Create sample data
        n_samples = 10
        complex_data = np.random.randn(n_samples, 48) + 1j * np.random.randn(n_samples, 48)

        partitions = phasor_data.partition_by_pmu(complex_data, partition_size=1)

        assert len(partitions) == 4
        for partition in partitions:
            assert partition.shape == (n_samples, 12)

    def test_pad_to_power_of_two(self):
        """Test padding to power of 2."""
        phasor_data = PhasorData()

        # Test with 12 features (should pad to 16)
        data = np.random.randn(5, 12)
        padded = phasor_data.pad_to_power_of_two(data)

        assert padded.shape == (5, 16)
        assert np.allclose(padded[:, :12], data)
        assert np.allclose(padded[:, 12:], 0)

    def test_complex_to_real_features(self):
        """Test complex to real conversion."""
        complex_data = np.array([[1 + 2j, 3 + 4j]])
        real_data = PhasorData.complex_to_real_features(complex_data)

        expected = np.array([[1, 2, 3, 4]])
        assert np.allclose(real_data, expected)


class TestSyntheticData:
    """Tests for synthetic data generation."""

    def test_create_synthetic_data(self):
        """Test synthetic data creation."""
        n_samples = 100
        complex_data, labels = create_synthetic_phasor_data(
            n_samples=n_samples,
            n_pmus=4,
            noise_level=0.1,
            anomaly_ratio=0.2,
            random_state=42,
        )

        # Check shapes
        assert complex_data.shape == (n_samples, 48)
        assert labels.shape == (n_samples,)

        # Check data is complex
        assert np.iscomplexobj(complex_data)

        # Check labels
        assert labels.min() >= 0
        assert labels.max() <= 5

        # Check anomaly ratio approximately
        n_anomalies = np.sum(labels > 0)
        assert 0.1 <= n_anomalies / n_samples <= 0.3

    def test_reproducibility(self):
        """Test that random_state ensures reproducibility."""
        data1, labels1 = create_synthetic_phasor_data(n_samples=50, random_state=42)
        data2, labels2 = create_synthetic_phasor_data(n_samples=50, random_state=42)

        assert np.allclose(data1, data2)
        assert np.array_equal(labels1, labels2)

    def test_anomaly_types(self):
        """Test that different anomaly types are generated."""
        complex_data, labels = create_synthetic_phasor_data(
            n_samples=1000,
            anomaly_ratio=0.5,
            random_state=42,
        )

        unique_labels = np.unique(labels)
        # Should have normal (0) and at least some anomaly types
        assert 0 in unique_labels
        assert len(unique_labels) > 1
