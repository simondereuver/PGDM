import numpy as np

# -----------------------------
# Utility functions
# -----------------------------
def skew(v):
    """Skew-symmetric matrix"""
    return np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])

def rotation_matrix(eta):
    """Euler angles (roll, pitch, yaw) -> body-to-world rotation"""
    phi, theta, psi = eta
    cphi, sphi = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cpsi, spsi = np.cos(psi), np.sin(psi)

    return np.array([
        [cpsi*cth, cpsi*sth*sphi - spsi*cphi, cpsi*sth*cphi + spsi*sphi],
        [spsi*cth, spsi*sth*sphi + cpsi*cphi, spsi*sth*cphi - cpsi*sphi],
        [-sth,     cth*sphi,                  cth*cphi]
    ])

# -----------------------------
# Ambient flow field
# -----------------------------
class FlowField:
    """
    Spatially varying ambient flow
    """
    def velocity(self, position):
        x, y, z = position
        return np.array([
            0.5 * np.sin(0.1 * y),
            0.3 * np.cos(0.1 * x),
            0.2 * np.sin(0.1 * z)
        ])

# -----------------------------
# Thruster model
# -----------------------------
class ThrusterModel:
    """
    Maps control inputs to forces/torques
    """
    def __init__(self, B):
        """
        B: (6 x n_thrusters) allocation matrix
        """
        self.B = B

    def forces(self, u):
        return self.B @ u

# -----------------------------
# Rigid-Body Underwater Vehicle
# -----------------------------
class RigidBodyUnderwaterVehicle:
    def __init__(self, dt=0.02):
        self.dt = dt

        # Mass & inertia
        self.m = 50.0
        self.I = np.diag([2.0, 2.5, 3.0])

        # Added mass
        self.M_A = np.diag([10, 10, 15, 1, 1, 1])

        # Drag coefficients
        self.D_lin = np.diag([8, 8, 10, 1, 1, 1])
        self.D_quad = np.diag([12, 12, 15, 2, 2, 2])

        # State
        self.pos = np.zeros(3)
        self.eta = np.zeros(3)     # roll, pitch, yaw
        self.nu = np.zeros(6)      # [u v w p q r]

        # Flow field
        self.flow = FlowField()

        # Thrusters
        B = np.eye(6)  # simple fully actuated model
        self.thrusters = ThrusterModel(B)

    # -------------------------
    # Hydrodynamics
    # -------------------------
    def hydrodynamic_forces(self, nu_r):
        """Drag forces"""
        lin = -self.D_lin @ nu_r
        quad = -self.D_quad @ np.abs(nu_r) * nu_r
        return lin + quad

    # -------------------------
    # Vector field mapping
    # -------------------------
    def external_vector_field(self, control):
        """
        Returns force/torque vector field:
        [Fx, Fy, Fz, Tx, Ty, Tz]
        """
        # Ambient current
        v_c = self.flow.velocity(self.pos)
        nu_c = np.hstack([v_c, np.zeros(3)])

        # Relative velocity
        nu_r = self.nu - nu_c

        # Hydrodynamics
        F_hydro = self.hydrodynamic_forces(nu_r)

        # Control forces
        F_ctrl = self.thrusters.forces(control)

        return F_hydro + F_ctrl

    # -------------------------
    # Dynamics integration
    # -------------------------
    def step(self, control):
        """
        One simulation step
        """
        # Mass matrix
        M_rb = np.block([
            [self.m * np.eye(3), np.zeros((3, 3))],
            [np.zeros((3, 3)), self.I]
        ])
        M = M_rb + self.M_A

        # External vector field
        tau = self.external_vector_field(control)

        # Rigid-body Coriolis
        v = self.nu[:3]
        w = self.nu[3:]
        C_rb = np.block([
            [np.zeros((3, 3)), -self.m * skew(v)],
            [-self.m * skew(v), -skew(self.I @ w)]
        ])

        # Acceleration
        nu_dot = np.linalg.solve(M, tau - C_rb @ self.nu)

        # Integrate velocities
        self.nu += nu_dot * self.dt

        # Integrate pose
        R = rotation_matrix(self.eta)
        self.pos += R @ self.nu[:3] * self.dt
        self.eta += self.nu[3:] * self.dt

        return {
            "position": self.pos.copy(),
            "orientation": self.eta.copy(),
            "velocity": self.nu.copy(),
            "vector_field": tau.copy()
        }
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class UVVisualizer:
    def __init__(self, lim=10):
        plt.ion()
        self.fig = plt.figure(figsize=(8, 8))
        self.ax = self.fig.add_subplot(111, projection="3d")

        self.ax.set_xlim(-lim, lim)
        self.ax.set_ylim(-lim, lim)
        self.ax.set_zlim(-lim, lim)

        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.ax.set_zlabel("Z")

    def draw(self, uv_state, flow_field):
        self.ax.cla()

        pos = uv_state["position"]
        eta = uv_state["orientation"]
        nu = uv_state["velocity"]
        tau = uv_state["vector_field"]

        # Rotation
        R = rotation_matrix(eta)

        # Body frame axes
        scale = 1.0
        axes = R @ np.eye(3) * scale

        self.ax.quiver(*pos, *axes[:, 0], color="r", linewidth=2)
        self.ax.quiver(*pos, *axes[:, 1], color="g", linewidth=2)
        self.ax.quiver(*pos, *axes[:, 2], color="b", linewidth=2)

        # Velocity vector
        self.ax.quiver(
            *pos,
            *nu[:3],
            color="blue",
            linewidth=2,
            label="Velocity"
        )

        # Flow vector
        flow = flow_field.velocity(pos)
        self.ax.quiver(
            *pos,
            *flow,
            color="green",
            linewidth=2,
            label="Flow"
        )

        # Force vector
        self.ax.quiver(
            *pos,
            *(tau[:3] * 0.05),
            color="red",
            linewidth=2,
            label="Force"
        )

        self.ax.set_title("Underwater Vehicle Dynamics")
        plt.pause(0.001)

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    uv = RigidBodyUnderwaterVehicle()
    viz = UVVisualizer()

    u = np.array([6, 0, 0, 100, 0, 0])  # forward thrust

    for _ in range(300):
        state = uv.step(u)
        viz.draw(state, uv.flow)

    plt.ioff()
    plt.show()
