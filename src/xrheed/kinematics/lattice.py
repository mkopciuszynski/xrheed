from __future__ import annotations

import copy
import logging
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

Vector = NDArray[np.float32]

AllowedCubicTypes = Literal["SC", "BCC", "FCC"]
AllowedPlanes = Literal["111", "110", "100"]

DEFAULT_REAL_LATTICE_SIZE = 10.0
DEFAULT_RECIPROCAL_LATTICE_SIZE = 5.0


class Lattice:
    """
    Represents a 2D lattice defined by two basis vectors (a1 and a2), or constructed from a specified plane of a cubic crystal.

    This class provides methods for:
      - Creating a lattice from custom basis vectors or from common cubic crystal planes (e.g., FCC (111)).
      - Generating both real-space and reciprocal-space lattices.
      - Rotating and scaling the lattice.
      - Plotting the real and reciprocal lattices.

    Attributes:
        a1 (Vector): First lattice basis vector in real space.
        a2 (Vector): Second lattice basis vector in real space.
        b1 (Vector): First reciprocal lattice vector.
        b2 (Vector): Second reciprocal lattice vector.
        real_lattice (NDArray): Array of real-space lattice points.
        recirpocal_lattice (NDArray): Array of reciprocal-space lattice points.
        label (Optional[str]): Optional label for identifying the lattice instance in plots and analysis.
    """

    def __init__(
        self,
        a1: list[float] | tuple[float, ...] | Vector,
        a2: list[float] | tuple[float, ...] | Vector,
        label: str | None = None,
    ) -> None:
        """
        Initializes a Lattice object with two basis vectors.

        Args:
            a1: First basis vector as a list, tuple, or NumPy array of 2 or 3 floats.
            a2: Second basis vector as a list, tuple, or NumPy array of 2 or 3 floats.
            label: Optional label for identifying the lattice in plots and analysis.

        Raises:
            ValueError: If the provided vectors are invalid or cannot be validated.
        """

        self.label: str | None = label

        self.a1: Vector = Lattice._validate_vector(a1)
        self.a2: Vector = Lattice._validate_vector(a2)

        self.b1: Vector
        self.b2: Vector
        self.b1, self.b2 = Lattice._calc_reciprocal_vectors(self.a1, self.a2)

        self.real_lattice: NDArray[np.float32]
        self.reciprocal_lattice: NDArray[np.float32]

        self._real_size: float = DEFAULT_REAL_LATTICE_SIZE
        self._reciprocal_size: float = DEFAULT_RECIPROCAL_LATTICE_SIZE

        self._regenerate_real_reciprocal()

        logger.debug(
            "Lattice initialized: label=%s a1=%s a2=%s b1=%s b2=%s",
            self.label,
            self.a1.tolist(),
            self.a2.tolist(),
            self.b1.tolist(),
            self.b2.tolist(),
        )

    def __copy__(self) -> Lattice:
        """
        Create a shallow copy of the Lattice object.

        Returns:
            Lattice: A shallow copy of the Lattice object.
        """
        cls: type[Lattice] = self.__class__
        new_lattice = cls.__new__(cls)
        new_lattice.label = self.label
        new_lattice.a1 = self.a1.copy()
        new_lattice.a2 = self.a2.copy()
        new_lattice.b1 = self.b1.copy()
        new_lattice.b2 = self.b2.copy()
        new_lattice.real_lattice = self.real_lattice.copy()
        new_lattice.reciprocal_lattice = self.reciprocal_lattice.copy()
        new_lattice._real_size = self._real_size
        new_lattice._reciprocal_size = self._reciprocal_size
        return new_lattice

    @property
    def real_lattice_size(self) -> float:
        """Get the current real lattice generation radius."""
        return self._real_size

    @real_lattice_size.setter
    def real_lattice_size(self, size: float) -> None:
        """Set new real lattice radius and regenerate the real-space lattice."""
        if size <= 0:
            raise ValueError("real_lattice_size must be positive.")

        self._real_size = float(size)
        self.real_lattice = Lattice.generate_lattice(
            self.a1, self.a2, space_size=self._real_size
        )

    @property
    def reciprocal_lattice_size(self) -> float:
        return self._reciprocal_size

    @reciprocal_lattice_size.setter
    def reciprocal_lattice_size(self, size: float) -> None:
        if size <= 0:
            raise ValueError("reciprocal_lattice_size must be positive.")

        self._reciprocal_size = float(size)
        self.reciprocal_lattice = Lattice.generate_lattice(
            self.b1, self.b2, space_size=self._reciprocal_size
        )

    def _regenerate_real_reciprocal(self):
        self.real_lattice = Lattice.generate_lattice(
            self.a1, self.a2, space_size=self._real_size
        )
        self.reciprocal_lattice = Lattice.generate_lattice(
            self.b1, self.b2, space_size=self._reciprocal_size
        )

    def __deepcopy__(self, memo: dict[int, object]) -> Lattice:
        """
        Create a deep copy of the Lattice object.

        Args:
            memo (dict): Memoization dictionary for deep copy.

        Returns:
            Lattice: A deep copy of the Lattice object.
        """
        cls: type[Lattice] = self.__class__
        new_lattice = cls.__new__(cls)
        memo[id(self)] = new_lattice
        new_lattice.label = copy.deepcopy(self.label, memo)
        new_lattice.a1 = copy.deepcopy(self.a1, memo)
        new_lattice.a2 = copy.deepcopy(self.a2, memo)
        new_lattice.b1 = copy.deepcopy(self.b1, memo)
        new_lattice.b2 = copy.deepcopy(self.b2, memo)
        new_lattice.real_lattice = copy.deepcopy(self.real_lattice, memo)
        new_lattice.reciprocal_lattice = copy.deepcopy(self.reciprocal_lattice, memo)
        new_lattice._real_size = self._real_size
        new_lattice._reciprocal_size = self._reciprocal_size
        return new_lattice

    def __repr__(self) -> str:
        """
        Return a concise string representation of the lattice, including the label and basis vectors a1 and a2.

        Returns:
            str: String representation of the lattice label and basis vectors.
        """
        return (
            f"Lattice: {self.label}\n"
            f"a1 = [{self.a1[0]:.3f}, {self.a1[1]:.3f}] A\n"
            f"a2 = [{self.a2[0]:.3f}, {self.a2[1]:.3f}] A"
        )

    @classmethod
    def from_bulk_cubic(
        cls,
        a: float = 1.0,
        cubic_type: AllowedCubicTypes = "FCC",
        plane: AllowedPlanes = "111",
        label: str | None = None,
    ) -> Lattice:
        """
        Create a 2D lattice from a bulk cubic crystal.

        Args:
            a (float): Lattice constant.
            cubic_type (str): Type of cubic crystal ('SC', 'BCC', 'FCC').
            plane (str): Miller indices of the plane ('111', '110', '100').
                label (Optional[str], optional): Label for identifying the lattice instance in plots and analysis. Defaults to None.

        Returns:
            Lattice: A Lattice object constructed from the specified cubic crystal and plane.

        Raises:
            NotImplementedError: If the specified cubic type or plane is not supported.
        """

        if cubic_type not in {"SC", "FCC", "BCC"}:
            raise ValueError("Unsupported cubic_type. Use 'SC', 'FCC', or 'BCC'.")
        if plane not in {"100", "110", "111"}:
            raise ValueError("Unsupported plane. Use '100', '110', or '111'.")

        if (cubic_type, plane) == ("SC", "100"):
            a1 = np.array([a, 0, 0], dtype=np.float32)
            a2 = np.array([0, a, 0], dtype=np.float32)

        elif (cubic_type, plane) == ("SC", "110"):
            a1 = np.array([a * np.sqrt(2), 0, 0], dtype=np.float32)
            a2 = np.array([0, a, 0], dtype=np.float32)

        elif (cubic_type, plane) == ("SC", "111"):
            a_surf = a * np.sqrt(2)
            a1 = np.array([0, a_surf, 0], dtype=np.float32)
            a2 = np.array(
                [a_surf * np.sqrt(3) * 0.5, a_surf * 0.5, 0], dtype=np.float32
            )

        elif (cubic_type, plane) == ("FCC", "100"):
            a1 = np.array([a * 0.5, a * 0.5, 0], dtype=np.float32)
            a2 = np.array([-a * 0.5, a * 0.5, 0], dtype=np.float32)

        elif (cubic_type, plane) == ("FCC", "110"):
            a1 = np.array([a * np.sqrt(2) * 0.5, 0, 0], dtype=np.float32)
            a2 = np.array([0, a, 0], dtype=np.float32)

        elif (cubic_type, plane) == ("FCC", "111"):
            a_surf = a / np.sqrt(2)
            a1 = np.array([0, a_surf, 0], dtype=np.float32)
            a2 = np.array(
                [a_surf * np.sqrt(3) * 0.5, a_surf * 0.5, 0], dtype=np.float32
            )

        elif (cubic_type, plane) == ("BCC", "100"):
            a1 = np.array([a, 0, 0], dtype=np.float32)
            a2 = np.array([0, a, 0], dtype=np.float32)

        elif (cubic_type, plane) == ("BCC", "110"):
            a1 = np.array([a * np.sqrt(2), 0, 0], dtype=np.float32)
            a2 = np.array([0, a, 0], dtype=np.float32)

        elif (cubic_type, plane) == ("BCC", "111"):
            a_surf = np.sqrt(6) * a / 3
            a1 = np.array([a_surf, 0, 0], dtype=np.float32)
            a2 = np.array([a_surf * 0.5, a_surf * np.sqrt(3) / 2, 0], dtype=np.float32)

        else:
            raise ValueError(f"Unsupported combination: {cubic_type} {plane}")

        return cls(a1, a2, label)

    @classmethod
    def from_surface_hex(cls, a: float = 1.0, label: str | None = None) -> Lattice:
        """
        Create a 2D hexagonal lattice from the given lattice constant.

        Args:
            a (float, optional): Lattice constant, the length of the primitive vectors. Defaults to 1.0.
                label (Optional[str], optional): Label for identifying the lattice instance in plots and analysis. Defaults to None.

        Returns:
            Lattice: An instance of the Lattice class initialized with hexagonal lattice vectors.
        """
        a1, a2 = Lattice.hex_lattice(a=a)
        return cls(a1, a2, label)

    def rotate(self, alpha: float = 0.0) -> None:
        """
        Rotate the lattice by a given angle (in degrees).

        Args:
            alpha (float): Rotation angle in degrees.
        """
        logger.info("Rotating Lattice by %.4f degrees: label=%s", alpha, self.label)
        self.a1 = np.dot(rotation_matrix(alpha), self.a1)
        self.a2 = np.dot(rotation_matrix(alpha), self.a2)

        self.b1, self.b2 = Lattice._calc_reciprocal_vectors(self.a1, self.a2)

        self._regenerate_real_reciprocal()

    def scale(self, lattice_scale: float = 1.0) -> None:
        """
        Scale the lattice vectors by a given factor.

        Args:
            lattice_scale (float): Scaling factor for the lattice vectors.
        """
        logger.info(
            "Scaling Lattice by factor %.4f: label=%s", lattice_scale, self.label
        )
        self.a1 = self.a1 * lattice_scale
        self.a2 = self.a2 * lattice_scale
        self.b1 = self.b1 / lattice_scale
        self.b2 = self.b2 / lattice_scale

        self._regenerate_real_reciprocal()

    def infer_fold_period(
        self,
        rel_tol: float = 1e-3,
        angle_tol_deg: float = 0.5,
        friedel: bool = True,
    ) -> float:
        """
        Infer the rotational fold period of the reciprocal lattice, in degrees.

        The reciprocal basis is reduced before checking for hexagonal or square
        symmetry. Other lattices use a 180-degree period when Friedel symmetry
        is enabled, or 360 degrees otherwise.

        Args:
            rel_tol: Relative tolerance for comparing reciprocal basis lengths.
            angle_tol_deg: Absolute tolerance, in degrees, for identifying a
                60- or 90-degree angle between basis vectors.
            friedel: Whether to treat opposite directions as equivalent when
                choosing the fallback period.

        Returns:
            The inferred angular period: 60, 90, 180, or 360 degrees.
        """
        b1 = np.asarray(self.b1[:2]).copy()
        b2 = np.asarray(self.b2[:2]).copy()

        for _ in range(100):
            n1_sq = np.dot(b1, b1)
            n2_sq = np.dot(b2, b2)
            if n1_sq == 0.0 or n2_sq == 0.0:
                return 180.0 if friedel else 360.0

            mu = np.rint(np.dot(b1, b2) / n1_sq)
            if mu != 0.0:
                b2 = b2 - mu * b1

            if np.dot(b2, b2) < n1_sq:
                b1, b2 = b2, b1
            else:
                break

        n1 = np.linalg.norm(b1)
        n2 = np.linalg.norm(b2)
        cos_gamma = np.clip(np.dot(b1, b2) / (n1 * n2), -1.0, 1.0)
        gamma_deg = abs(np.degrees(np.arccos(cos_gamma)))
        gamma_folded = min(gamma_deg, 180.0 - gamma_deg)

        equal_lengths = np.isclose(n1, n2, rtol=rel_tol, atol=0.0)

        if equal_lengths and abs(gamma_folded - 60.0) <= angle_tol_deg:
            return 60.0
        if equal_lengths and abs(gamma_folded - 90.0) <= angle_tol_deg:
            return 90.0
        return 180.0 if friedel else 360.0


    def reciprocal_rings(
        self,
        *,
        with_angles: bool = False,
        tol: float = 1e-5,
        include_origin: bool = False,
        fold_period: float | None = None,
    ) -> NDArray[np.float32] | tuple[NDArray[np.float32], NDArray[np.float32]]:
        """
        Return grouped reciprocal-space radii, optionally with ring angles.

        Points are grouped by distance using ``tol``; each ring radius is the
        mean distance of its points. When requested, each ring is paired with
        its smallest non-negative angle after folding by ``fold_period``.

        Args:
            with_angles: Whether to also return one folded angle per ring.
            tol: Absolute distance tolerance for grouping points and, when
                ``include_origin`` is false, excluding points near the origin.
            include_origin: Whether to include points at or near the origin.
            fold_period: Angular period in degrees. If omitted, infer it from
                the reciprocal basis. Used only when ``with_angles`` is true.

        Returns:
            Sorted ring radii as a float32 array. If ``with_angles`` is true,
            return a tuple containing the radii and corresponding float32
            angles, both in ascending-radius order.
        """
        if self.reciprocal_lattice.size == 0:
            empty = np.empty(0, dtype=np.float32)
            return (empty, empty) if with_angles else empty

        pts = self.reciprocal_lattice
        distances = np.linalg.norm(pts, axis=1)

        mask = distances <= self.reciprocal_lattice_size
        if not include_origin:
            mask &= distances > tol

        distances = distances[mask]
        if distances.size == 0:
            empty = np.empty(0, dtype=np.float32)
            return (empty, empty) if with_angles else empty

        order = np.argsort(distances)
        distances = distances[order]

        boundaries = np.flatnonzero(np.diff(distances) > tol) + 1
        starts = np.r_[0, boundaries]
        ends = np.r_[boundaries, distances.size]

        ring_distances = np.array(
            [distances[s:e].mean() for s, e in zip(starts, ends)],
            dtype=np.float32,
        )
        if not with_angles:
            return ring_distances

        pts = pts[mask][order]
        period = (
            self.infer_fold_period()
            if fold_period is None
            else float(fold_period)
        )
        angles = np.mod(np.degrees(np.arctan2(pts[:, 1], pts[:, 0])) % 360.0, period)
        angles = np.where(np.isclose(angles, period, atol=1e-4), 0.0, angles)

        ring_angles = np.array(
            [angles[s:e].min() for s, e in zip(starts, ends)],
            dtype=np.float32,
        )
        return ring_distances, ring_angles

    def plot_real(
        self,
        ax: Axes | None = None,
        space_size: float = 10.0,
        show_vectors: bool = True,
        **kwargs,
    ) -> Axes:
        """
        Plot the real-space lattice points and basis vectors on a 2D matplotlib Axes.

        Args:
            ax (plt.Axes, optional): Matplotlib Axes object to plot on. If None, a new figure and axes are created.
            space_size (float): Range for axis limits.
            show_vectors (bool): Whether to draw the a1 and a2 basis vectors.
            **kwargs: Additional keyword arguments passed to plt.plot.

        Returns:
            Axes: The matplotlib Axes object used for plotting.
        """
        if ax is None:
            _, ax = plt.subplots()

        if "marker" not in kwargs:
            kwargs["marker"] = "o"

        ax.scatter(
            self.real_lattice[:, 0], self.real_lattice[:, 1], label=self.label, **kwargs
        )

        if show_vectors:
            # Plot a1 and a2 vectors from origin
            ax.arrow(
                0,
                0,
                self.a1[0],
                self.a1[1],
                head_width=0.3,
                head_length=1,
                fc="r",
                ec="r",
                length_includes_head=True,
                label="a1",
            )
            ax.arrow(
                0,
                0,
                self.a2[0],
                self.a2[1],
                head_width=0.3,
                head_length=1,
                fc="g",
                ec="g",
                length_includes_head=True,
                label="a2",
            )

        ax.set_xlim(-space_size, space_size)
        ax.set_ylim(-space_size, space_size)
        ax.set_xlabel("$x$ (Å)")
        ax.set_ylabel("$y$ (Å)")
        ax.set_aspect(1)

        return ax

    def plot_reciprocal(
        self, ax: Axes | None = None, space_size: float = 5.0, **kwargs
    ) -> Axes:
        """
        Plot the reciprocal-space lattice points on a 2D matplotlib Axes.

        Args:
            ax (plt.Axes, optional): Matplotlib Axes object to plot on. If None, a new figure and axes are created.
            space_size (float): Range for axis limits.
            **kwargs: Additional keyword arguments passed to plt.plot.

        Returns:
            Axes: The matplotlib Axes object used for plotting.
        """
        if ax is None:
            _, ax = plt.subplots()

        if "marker" not in kwargs:
            kwargs["marker"] = "o"

        ax.scatter(
            self.reciprocal_lattice[:, 1],
            self.reciprocal_lattice[:, 0],
            label=self.label,
            **kwargs,
        )
        # ax.plot(0, 0, "or")

        ax.set_xlabel("$k_y$ (1/Å)")
        ax.set_ylabel("$k_x$ (1/Å)")

        ax.set_xlim(-space_size, space_size)
        ax.set_ylim(-space_size, space_size)
        ax.set_aspect(1)
        return ax

    @staticmethod
    def hex_lattice(a: float) -> tuple[Vector, Vector]:
        """
        Generate basis vectors for a 2D hexagonal lattice.

        Args:
            a (float): Lattice constant.

        Returns:
            Tuple[Vector, Vector]: Two basis vectors for the hexagonal lattice.
        """
        a1 = np.array([0.0, a, 0.0], dtype=np.float32)
        a2 = np.array([a * np.sqrt(3) * 0.5, a * 0.5, 0.0], dtype=np.float32)

        return a1, a2

    @staticmethod
    def _validate_vector(vector: list[float] | tuple[float, ...] | Vector) -> Vector:
        """
        Validate that the vector is a list, tuple, or ndarray of size (2,) or (3,).

        Args:
            vector: Input vector as a list, tuple, or NumPy array.

        Returns:
            Vector: Validated 3D vector.

        Raises:
            TypeError: If the input is not a list, tuple, or ndarray, or has invalid shape.
        """
        if isinstance(vector, (list, tuple)):
            vector = np.array(vector, dtype=np.float32)
        elif isinstance(vector, np.ndarray):
            vector = vector.astype(np.float32)
        else:
            raise TypeError("Vector must be tuple, list or ndarray.")

        if vector.shape == (2,):
            vector = np.append(vector, np.float32(0.0))

        if vector.shape != (3,):
            raise TypeError("Vector must be of size (2,) or (3,).")
        return vector

    @staticmethod
    def _calc_reciprocal_vectors(a1: Vector, a2: Vector) -> tuple[Vector, Vector]:
        """
        Calculate the reciprocal lattice vectors for a 2D lattice.

        Args:
            a1 (Vector): First real-space basis vector.
            a2 (Vector): Second real-space basis vector.

        Returns:
            Tuple[Vector, Vector]: Two reciprocal lattice vectors.
        """
        n: Vector = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        surf: np.float32 = np.float32(abs(np.dot(a1, np.cross(a2, n))))

        b1 = 2 * np.float32(np.pi) / surf * np.cross(a2, n)
        b2 = 2 * np.float32(np.pi) / surf * np.cross(n, a1)

        return b1, b2

    @staticmethod
    def generate_lattice(
        v1: Vector, v2: Vector, space_size: float = 70.0
    ) -> NDArray[np.float32]:
        """
        Generate a grid of lattice points within a specified space size.

        Args:
            v1 (Vector): First lattice vector.
            v2 (Vector): Second lattice vector.
            space_size (float): The size of the rectangular area in which to generate lattice points.

        Returns:
            NDArray: Array of lattice points within the specified area.
        """
        vec_num_x = int(space_size * 2 / max(abs(v1[0]), abs(v2[0])))
        vec_num_y = int(space_size * 2 / max(abs(v1[1]), abs(v2[1])))

        # Generate a grid of coefficients for the linear combinations
        i_vals = np.arange(-vec_num_x, vec_num_x, dtype=np.float32)
        j_vals = np.arange(-vec_num_y, vec_num_y, dtype=np.float32)
        mi, mj = np.meshgrid(i_vals, j_vals)
        mi = mi.flatten()
        mj = mj.flatten()

        # Generate lattice points using linear combinations (vectorized)
        lattice = np.outer(mi, v1) + np.outer(mj, v2)

        # Filter points that are within the circle (vectorized)
        distances = np.linalg.norm(lattice, axis=1)
        lattice = lattice[distances <= space_size]

        return lattice.astype(np.float32)


def rotation_matrix(alpha: float = 0.0) -> NDArray[np.float32]:
    """
    Construct a 3x3 right-handed rotation matrix representing an active rotation
    about the global z-axis.

    The rotation follows the right-hand rule: a positive angle corresponds to a
    counterclockwise rotation when looking along the +z axis toward the origin.
    The matrix is intended to be applied to 3D column vectors.

    Args:
        alpha (float): Rotation angle in degrees.

    Returns:
        NDArray[np.float32]: A 3x3 rotation matrix R_z(alpha) such that:
            - the z-component remains unchanged,
            - the x-axis rotates toward the y-axis for alpha > 0.
    """
    alpha_rad = np.float32(np.deg2rad(alpha))

    return np.array(
        [
            [np.cos(alpha_rad), -np.sin(alpha_rad), 0.0],
            [np.sin(alpha_rad), np.cos(alpha_rad), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
