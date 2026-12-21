"""
Interactive 3D CAD Geometry Builder using Plotly Mesh3d
Generates rotatable 3D layered visualizations of:
1. Rectangular Microstrip Patch Antenna (Ground Plane, Dielectric Substrate, Patch, Feedline, Port)
2. Circular Microstrip Patch Antenna (Ground Plane, Dielectric Substrate, Circular Disc, Feedline, Port)
3. Rectangular / Circular Waveguide Cavity
"""

import numpy as np
import plotly.graph_objects as go


def _add_box_mesh(fig, x0, x1, y0, y1, z0, z1, color, opacity=1.0, name="Box", showscale=False):
    """Adds a solid 3D rectangular prism to a Plotly figure."""
    vx = [x0, x1, x1, x0, x0, x1, x1, x0]
    vy = [y0, y0, y1, y1, y0, y0, y1, y1]
    vz = [z0, z0, z0, z0, z1, z1, z1, z1]
    i = [7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2]
    j = [3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3]
    k = [0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6]
    fig.add_trace(go.Mesh3d(
        x=vx, y=vy, z=vz, i=i, j=j, k=k,
        color=color, opacity=opacity, name=name, showlegend=True,
        flatshading=True, hoverinfo="name"
    ))


def _add_cylinder_mesh(fig, cx, cy, z0, z1, radius, color, opacity=1.0, name="Cylinder", n_pts=48):
    """Adds a solid 3D cylinder (or thin disc) to a Plotly figure."""
    angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    x_ring = cx + radius * np.cos(angles)
    y_ring = cy + radius * np.sin(angles)

    # Vertices: bottom ring (0..n-1), top ring (n..2n-1), bottom center (2n), top center (2n+1)
    vx = np.concatenate([x_ring, x_ring, [cx, cx]])
    vy = np.concatenate([y_ring, y_ring, [cy, cy]])
    vz = np.concatenate([np.full(n_pts, z0), np.full(n_pts, z1), [z0, z1]])

    i_idx, j_idx, k_idx = [], [], []
    b_ctr = 2 * n_pts
    t_ctr = 2 * n_pts + 1
    for idx in range(n_pts):
        nxt = (idx + 1) % n_pts
        # Bottom cap
        i_idx.append(b_ctr); j_idx.append(nxt); k_idx.append(idx)
        # Top cap
        i_idx.append(t_ctr); j_idx.append(n_pts + idx); k_idx.append(n_pts + nxt)
        # Side quad -> 2 triangles
        i_idx.append(idx); j_idx.append(nxt); k_idx.append(n_pts + nxt)
        i_idx.append(idx); j_idx.append(n_pts + nxt); k_idx.append(n_pts + idx)

    fig.add_trace(go.Mesh3d(
        x=vx, y=vy, z=vz, i=i_idx, j=j_idx, k=k_idx,
        color=color, opacity=opacity, name=name, showlegend=True,
        flatshading=True, hoverinfo="name"
    ))


def build_rectangular_patch_3d(L_mm, W_mm, h_mm, Lg_mm, Wg_mm, Wf_mm, y0_mm):
    """Builds interactive 3D Plotly figure of a Rectangular Microstrip Patch with Ground Plane & Inset Feed."""
    fig = go.Figure()
    t_cu = 0.08  # Visual copper thickness (mm)

    # 1. Ground Plane (bottom copper)
    _add_box_mesh(fig, -Wg_mm/2, Wg_mm/2, -Lg_mm/2, Lg_mm/2, -t_cu, 0.0,
                  color="#B45309", opacity=0.95, name="Ground Plane (Copper)")

    # 2. Dielectric Substrate
    _add_box_mesh(fig, -Wg_mm/2, Wg_mm/2, -Lg_mm/2, Lg_mm/2, 0.0, h_mm,
                  color="#10B981", opacity=0.45, name="Dielectric Substrate")

    # 3. Main Radiating Patch (split visually if inset y0 > 0)
    y0_eff = min(max(y0_mm, 0.0), L_mm * 0.45)
    if y0_eff > 0.3:
        # Upper solid part of patch
        _add_box_mesh(fig, -W_mm/2, W_mm/2, -L_mm/2 + y0_eff, L_mm/2, h_mm, h_mm + t_cu,
                      color="#F59E0B", opacity=1.0, name="Radiating Patch")
        # Left & Right wings around inset slot
        gap = max(Wf_mm * 0.4, 0.8)
        wing_x1 = -Wf_mm/2 - gap
        wing_x2 = Wf_mm/2 + gap
        if wing_x1 > -W_mm/2:
            _add_box_mesh(fig, -W_mm/2, wing_x1, -L_mm/2, -L_mm/2 + y0_eff, h_mm, h_mm + t_cu,
                          color="#F59E0B", opacity=1.0, name="Patch Wing L")
            _add_box_mesh(fig, wing_x2, W_mm/2, -L_mm/2, -L_mm/2 + y0_eff, h_mm, h_mm + t_cu,
                          color="#F59E0B", opacity=1.0, name="Patch Wing R")
    else:
        _add_box_mesh(fig, -W_mm/2, W_mm/2, -L_mm/2, L_mm/2, h_mm, h_mm + t_cu,
                      color="#F59E0B", opacity=1.0, name="Radiating Patch")

    # 4. Feedline from ground edge (-Lg/2) up to inset point (-L/2 + y0)
    _add_box_mesh(fig, -Wf_mm/2, Wf_mm/2, -Lg_mm/2, -L_mm/2 + y0_eff, h_mm, h_mm + t_cu,
                  color="#FBBF24", opacity=1.0, name="50Ω Feedline")

    # 5. Lumped Port excitation sheet
    _add_box_mesh(fig, -Wf_mm/2, Wf_mm/2, -Lg_mm/2 - 0.15, -Lg_mm/2, 0.0, h_mm,
                  color="#EF4444", opacity=0.9, name="50Ω Lumped Port")

    max_dim = max(Wg_mm, Lg_mm) * 0.6
    fig.update_layout(
        title=f"3D CAD Model: Rectangular Patch ({L_mm:.1f}×{W_mm:.1f} mm | Ground: {Lg_mm:.1f}×{Wg_mm:.1f} mm)",
        scene=dict(
            xaxis=dict(title="X (mm)", range=[-max_dim, max_dim]),
            yaxis=dict(title="Y (mm)", range=[-max_dim, max_dim]),
            zaxis=dict(title="Z (mm)", range=[-4, h_mm + 8]),
            aspectmode="manual",
            aspectratio=dict(x=1, y=1, z=0.35),
            camera=dict(eye=dict(x=1.4, y=-1.4, z=1.1))
        ),
        height=440,
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.7)")
    )
    return fig


def build_circular_patch_3d(a_mm, h_mm, Lg_mm, Wg_mm, Wf_mm, rho0_mm):
    """Builds interactive 3D Plotly figure of a Circular Microstrip Patch Antenna."""
    fig = go.Figure()
    t_cu = 0.08

    # 1. Ground Plane
    _add_box_mesh(fig, -Wg_mm/2, Wg_mm/2, -Lg_mm/2, Lg_mm/2, -t_cu, 0.0,
                  color="#B45309", opacity=0.95, name="Ground Plane (Copper)")

    # 2. Dielectric Substrate
    _add_box_mesh(fig, -Wg_mm/2, Wg_mm/2, -Lg_mm/2, Lg_mm/2, 0.0, h_mm,
                  color="#10B981", opacity=0.45, name="Dielectric Substrate")

    # 3. Circular Copper Patch Disc
    _add_cylinder_mesh(fig, 0.0, 0.0, h_mm, h_mm + t_cu, a_mm,
                       color="#F59E0B", opacity=1.0, name="Circular Patch (Radius a)")

    # 4. Inset / Microstrip Feedline reaching inward to radial offset -rho0
    inset_y = -min(max(rho0_mm, 0.5), a_mm * 0.9)
    _add_box_mesh(fig, -Wf_mm/2, Wf_mm/2, -Lg_mm/2, inset_y, h_mm, h_mm + t_cu,
                  color="#FBBF24", opacity=1.0, name="50Ω Feedline")

    # 5. Lumped Port
    _add_box_mesh(fig, -Wf_mm/2, Wf_mm/2, -Lg_mm/2 - 0.15, -Lg_mm/2, 0.0, h_mm,
                  color="#EF4444", opacity=0.9, name="50Ω Port")

    max_dim = max(Wg_mm, Lg_mm) * 0.6
    fig.update_layout(
        title=f"3D CAD Model: Circular Patch (Radius={a_mm:.2f} mm | Ground: {Lg_mm:.1f}×{Wg_mm:.1f} mm)",
        scene=dict(
            xaxis=dict(title="X (mm)", range=[-max_dim, max_dim]),
            yaxis=dict(title="Y (mm)", range=[-max_dim, max_dim]),
            zaxis=dict(title="Z (mm)", range=[-4, h_mm + 8]),
            aspectmode="manual",
            aspectratio=dict(x=1, y=1, z=0.35),
            camera=dict(eye=dict(x=1.4, y=-1.4, z=1.1))
        ),
        height=440,
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.7)")
    )
    return fig


def build_waveguide_3d(wg_type="Rectangular Waveguide", a_mm=58.17, b_mm=29.08, length_mm=120.0, radius_mm=32.0):
    """Builds interactive 3D Plotly model of a Rectangular/Circular Waveguide."""
    fig = go.Figure()
    wall = 2.0
    if "Rectangular" in wg_type or "SIW" in wg_type:
        # Outer metallic walls (4 walls)
        _add_box_mesh(fig, -a_mm/2 - wall, a_mm/2 + wall, 0, length_mm, -wall, 0, "#94A3B8", 0.9, "Bottom Wall")
        _add_box_mesh(fig, -a_mm/2 - wall, a_mm/2 + wall, 0, length_mm, b_mm, b_mm + wall, "#94A3B8", 0.4, "Top Wall")
        _add_box_mesh(fig, -a_mm/2 - wall, -a_mm/2, 0, length_mm, 0, b_mm, "#64748B", 0.85, "Side Wall L")
        _add_box_mesh(fig, a_mm/2, a_mm/2 + wall, 0, length_mm, 0, b_mm, "#64748B", 0.85, "Side Wall R")
        # Inner cavity wave port highlight
        _add_box_mesh(fig, -a_mm/2, a_mm/2, -0.2, 0.2, 0, b_mm, "#EF4444", 0.7, "Wave Port 1")
        _add_box_mesh(fig, -a_mm/2, a_mm/2, length_mm - 0.2, length_mm + 0.2, 0, b_mm, "#3B82F6", 0.7, "Wave Port 2")
        title = f"3D {wg_type} (a={a_mm:.1f} mm, b={b_mm:.1f} mm, Length={length_mm:.0f} mm)"
    else:
        # Circular waveguide cylinder shell
        _add_cylinder_mesh(fig, 0, 0, 0, length_mm, radius_mm + wall, "#64748B", 0.45, "Metallic Shell")
        _add_cylinder_mesh(fig, 0, 0, 0, length_mm, radius_mm, "#38BDF8", 0.25, "Inner Dielectric/Air Core")
        title = f"3D Circular Waveguide (Radius={radius_mm:.1f} mm, Length={length_mm:.0f} mm)"

    fig.update_layout(
        title=title,
        scene=dict(aspectmode="data", camera=dict(eye=dict(x=1.5, y=-1.5, z=0.9))),
        height=400,
        margin=dict(l=0, r=0, t=40, b=0)
    )
    return fig
