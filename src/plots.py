import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import plotly.graph_objects as go

import src.utils as u

from src import get_run_directory
from matplotlib.colors import ListedColormap


COLORS = ["blue", "teal", "red"]  # one per surface, innermost first


def mass_level(PC, mass):
    """Density level whose superlevel set holds `mass` of the total mass."""
    v = np.sort(PC.ravel())[::-1]
    return v[np.searchsorted(np.cumsum(v) / v.sum(), mass)]


class Plots:
    def __init__(
        self,
        gpr,
        conj,
        mci,
        save_data,
    ):

        self._figs = []
        self._axes = []
        self._save_as = []

        self.gpr = gpr
        self.conj = conj

        if isinstance(mci, tuple):
            self.probability = np.exp(mci[0][-1][1])
            self.mci_stats = mci
        else:
            self.probability = np.exp(mci)
            self.mci_stats = None

        x_lim, y_lim, z_lim = conj.compute_search_limits()
        self.box = [x_lim, y_lim, z_lim]

        self.save_data = save_data


    def report_probability(self):

        print(f"\nTotal probability of collision: Pc={self.probability}")

        if self.mci_stats:

            mean = self.mci_stats[0]
            lci = self.mci_stats[1]
            uci = self.mci_stats[2]
            lpe = self.mci_stats[3]
            upe = self.mci_stats[4]

            span = np.arange(lci.shape[0])

            fig, ax = plt.subplots(figsize=(8, 5))
            ax.fill_between(
                span, lpe[:,0], upe[:,0],
                color='blue',
                alpha=0.1,
                label='2.5% to 97.5% Percentiles'
            )
            ax.fill_between(
                span, lci[:,0], uci[:,0],
                color='blue',
                alpha=0.3,
                label='95% Confidence Interval'
            )
            ax.plot(
                span, mean[:,0],
                color='blue',
                label='Including variance of g(x)',
                linewidth=1
            )
            ax.fill_between(
                span,
                lpe[:,1],
                upe[:,1],
                color='red',
                alpha=0.1,
                label='2.5% to 97.5% Percentiles'
            )
            ax.fill_between(
                span, lci[:,1], uci[:,1],
                color='red',
                alpha=0.3,
                label='95% Confidence Interval'
            )
            ax.plot(span, mean[:,1],
                color='red',
                label='Plug-in mean of g(x)',
                linewidth=1
            )
            ax.legend(loc='lower right')


            self._figs.append(fig)
            self._axes.append(ax)
            self._save_as.append("mci_conv")

            if self.save_data:
                tikz_path = get_run_directory() / "tikz"
                tikz_path.parent.mkdir(parents=True, exist_ok=True)

                print(f"  saved tikz data for Monte Carlo convergence:")
                for item in [(mean, "mean"), (lci, "low_ci"), (uci, "up_ci"), (lpe, "low_percentile"), (upe, "up_percentile")]:
                    item_val = item[0]
                    item_prefix = item[1]
                    data = np.column_stack((
                        np.linspace(1, len(item_val), len(item_val)),
                        item_val,
                    ))
                    np.savetxt(f"{tikz_path}/tikz_{item_prefix}.dat", data, fmt="%.8f")
                    print(f"    {tikz_path}/{item_prefix}.dat")


    def generate_meshgrid(self, grid):

        x_lim, y_lim, z_lim = self.box

        self.x_grid, self.y_grid, self.z_grid = np.mgrid[
            -x_lim:x_lim:grid*1j,
            -y_lim:y_lim:grid*1j,
            -z_lim:z_lim:grid*1j
        ]
        self.mid = int((len(self.x_grid))/2)

        # Convert to tensorflow tensor to evaluate the gp model in one batch
        XYZ = np.stack([
            self.x_grid.ravel(),
            self.y_grid.ravel(),
            self.z_grid.ravel()],
            axis=1
        )
        XYZ = tf.convert_to_tensor(XYZ, dtype=tf.float64)

        self.xyz=XYZ

        # Prior 3D distribution
        const = 1.0/(2*np.pi*np.sqrt(np.linalg.det(self.conj.cov_eci)))
        self.s_grid_prior = u.gaussian_3d(
            self.x_grid,
            self.y_grid,
            self.z_grid,
            self.conj.cov_eci
        )
        self.p_grid_prior = const*np.exp(-0.5*self.s_grid_prior)

        # GP evaluation
        mean, _ = self.gpr.predict(XYZ)

        # Posterior 3D distribution
        self. s_grid_post = (1/self.conj.epsilon)*mean.numpy().reshape(self.z_grid.shape)
        self.p_grid_post = np.multiply(np.exp(-self.s_grid_post),self.p_grid_prior)
        self.p_grid_post /= float(self.probability)

    def plot_trajectories(self, ocp) -> None:

        _, p1, p2, _ = ocp(np.zeros((3,1)))

        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        ax.plot(p1[0,:], p1[1,:], p1[2,:], 'r')
        ax.plot(p2[0,:], p2[1,:], p2[2,:], 'r')
        ax.plot(self.conj.s1[0,:], self.conj.s1[1,:], self.conj.s1[2,:], 'b')
        ax.plot(self.conj.s2[0,:], self.conj.s2[1,:], self.conj.s2[2,:], 'b')
        # ax.set_box_aspect(1.0)
        center = np.array(p1[0:3, -1]).flatten()
        self.set_focus_3d(ax, center, 1e4)

        self._figs.append(fig)
        self._axes.append(ax)
        self._save_as.append("instanton")


    # def surf_posterior_density(self, name: str) -> None:

    #     fig = plt.figure()
    #     ax1 = fig.add_subplot(111, projection='3d')
    #     surf1 = ax1.plot_surface(
    #         self.y_grid, self.z_grid, self.p_grid_prior,
    #         cmap='viridis'
    #     )
    #     fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=10)
    #     ax1.set_xlabel("dy")
    #     ax1.set_ylabel("dz")
    #     ax1.set_title("Prior")

    #     fig = plt.figure()
    #     ax2 = fig.add_subplot(111, projection='3d')
    #     surf2 = ax2.plot_surface(
    #         self.y_grid, self.z_grid, self.p_grid_post,
    #         cmap='viridis'
    #     )
    #     fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=10)
    #     ax2.set_xlabel("dy")
    #     ax2.set_ylabel("dz")
    #     ax2.set_title("Posterior")

    #     self._figs.append(fig)
    #     self._axes.append((ax1,ax2))
    #     self._save_as.append(name)


    def contour_posterior_density(self, name: str) -> None:

        fig, axes = plt.subplots(1, 2)  # 1 row, 2 columns
        prio_xz = axes[0].contourf(
            self.x_grid[:,self.mid,:],
            self.z_grid[:,self.mid,:],
            self.p_grid_prior[:,self.mid,:],
            levels=50,
            cmap=self.contour_color_maps([0.0,0.0,1.0],50)
        )
        post_xz = axes[0].contourf(
            self.x_grid[:,self.mid,:],
            self.z_grid[:,self.mid,:],
            self.p_grid_post[:,self.mid,:],
            levels=50,
            cmap=self.contour_color_maps([1.0,0.0,0.0],50)
        )
        axes[0].set_xlabel("dx")
        axes[0].set_ylabel("dz")

        # YZ PROJECTION
        prio_yz = axes[1].contourf(
            self.y_grid[self.mid,:,:],
            self.z_grid[self.mid,:,:],
            self.p_grid_prior[self.mid,:,:],
            levels=50,
            cmap=self.contour_color_maps([0.0,0.0,1.0],50)
        )
        post_yz = axes[1].contourf(
            self.y_grid[self.mid,:,:],
            self.z_grid[self.mid,:,:],
            self.p_grid_post[self.mid,:,:],
            levels=50,
            cmap=self.contour_color_maps([1.0,0.0,0.0],50)
        )
        axes[1].set_xlabel("dy")
        axes[1].set_ylabel("dz")

        for ax in axes:
            ax.set_aspect('equal')

        self._figs.append(fig)
        self._axes.append(axes)
        self._save_as.append(name)


    def scatter3_posterior_density(self, name):

        threshold1 = 0.1*self.p_grid_prior.max()
        threshold2 = 0.1*self.p_grid_post.max()

        mask1 = self.p_grid_prior > threshold1
        mask2 = self.p_grid_post > threshold2

        density1 = self.p_grid_prior[mask1]
        density2 = self.p_grid_post[mask2]

        alpha1 = density1 / density1.max()
        alpha2 = density2 / density2.max()

        alpha1 = 0.3 * alpha1
        alpha2 = 0.3 * alpha2

        blue = np.zeros((len(density1), 4))
        red  = np.zeros((len(density2), 4))

        blue[:, 2] = 0.9  # Blue
        blue[:, 3] = alpha1  # Alpha
        red[:, 0] = 1  # Red
        red[:, 3] = alpha2  # Alpha

        fig = plt.figure(figsize=(8, 7))
        ax = fig.add_subplot(111, projection="3d")

        prior = ax.scatter(
            self.x_grid[mask1],
            self.y_grid[mask1],
            self.z_grid[mask1],
            c=blue,
            s=10,
            depthshade=False
        )
        post = ax.scatter(
            self.x_grid[mask2],
            self.y_grid[mask2],
            self.z_grid[mask2],
            c=red,
            s=5,
            depthshade=False
        )

        # fig.colorbar(post, ax=ax, label="Probability density")

        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_aspect('equal')

        self._figs.append(fig)
        self._axes.append(ax)
        self._save_as.append(name)

        if self.save_data:
            tikz_path = get_run_directory() / "tikz"
            tikz_path.parent.mkdir(parents=True, exist_ok=True)
            data_prior = np.column_stack((
                self.x_grid[mask1].ravel(),
                self.y_grid[mask1].ravel(),
                self.z_grid[mask1].ravel(),
                alpha1
            ))
            data_post = np.column_stack((
                self.x_grid[mask2].ravel(),
                self.y_grid[mask2].ravel(),
                self.z_grid[mask2].ravel(),
                alpha2
            ))
            np.savetxt(f"{tikz_path}/tikz_prior_iso.dat", data_prior, fmt="%.8f")
            np.savetxt(f"{tikz_path}/tikz_post_iso.dat", data_post, fmt="%.8f")
            print(f"  saved tikz data for scatter plot (N vertices, XYZA):")
            print(f"    prior density {data_prior.shape} | {tikz_path}/tikz_prior_iso.dat")
            print(f"    posterior density {data_post.shape} | {tikz_path}/tikz_post_iso.dat")



    def overlay_acquisition_points(self, name, data):

        for i, n in enumerate(self._save_as):
            if name == n:
                querypoints = data.query_points.numpy()
                self._axes[i].scatter(
                    querypoints[:, 0],
                    querypoints[:, 1],
                    querypoints[:, 2],
                    color='black',
                    s=20,
                    marker='+',
                    label='Acquired points',
                    depthshade=False
                )
                self._save_as[i] += "_acq_points"

                if self.save_data:
                    tikz_path = get_run_directory() / "tikz"
                    tikz_path.parent.mkdir(parents=True, exist_ok=True)
                    print(f"  saved tikz data for acquisition points:")
                    for name, rows in [("acq0", slice(0, 10)), ("acq1", slice(10, 90)), ("acq2", slice(90, 110))]:
                        np.savetxt(f"{tikz_path}/tikz_{name}.dat", querypoints[rows, :3] * 1e-3, fmt="%.8f")
                        print(f"    {tikz_path}/tikz_{name}.dat")


    def overlay_sampling_box(self, name):

        from itertools import product, combinations

        x_lim, y_lim, z_lim = self.box

        # generate all 8 corners of the box
        corners = np.array(list(product(
            [-x_lim, x_lim],
            [-y_lim, y_lim],
            [-z_lim, z_lim]
        )))

        index = None
        if name + "_acq_points" in self._save_as:
            index = self._save_as.index(name + "_acq_points")
        elif name in self._save_as:
            index = self._save_as.index(name)

        # draw edges: connect points that differ in only one coordinate
        if index is not None:
            for c1, c2 in combinations(range(8), 2):
                diff = np.abs(corners[c1] - corners[c2])
                if np.sum(diff > 0) == 1:  # only one axis differs then draw edge
                    self._axes[index].plot(
                        *zip(corners[c1], corners[c2]),
                        linewidth=1,
                        color='k',
                    )

            self._save_as[index] += "_box"


    def plotly3_posterior_density(self):

        mx = np.max(self.p_grid_post)

        fig = go.Figure()
        fig.add_trace(go.Isosurface(
            x=self.x_grid[::2].flatten(),
            y=self.y_grid[::2].flatten(),
            z=self.z_grid[::2].flatten(),
            value=(1/mx)*self.p_grid_post[::2].flatten(),
            opacity=0.6,
            colorscale="Reds",
            caps=dict(x_show=False, y_show=False, z_show=False),
            isomin=0.2,
            isomax=0.8,
            surface_count=4,
            name="Posterior"
        ))

        mx = np.max(self.p_grid_prior)

        fig.add_trace(go.Isosurface(
            x=self.x_grid[::2].flatten(),
            y=self.y_grid[::2].flatten(),
            z=self.z_grid[::2].flatten(),
            value=(1/mx)*self.p_grid_prior[::2].flatten(),
            opacity=0.6,
            colorscale="Blues",
            caps=dict(x_show=False, y_show=False, z_show=False),
            isomin=0.2,
            isomax=0.8,
            surface_count=4,
            name="Prior"
        ))

        fig.update_layout(
            scene=dict(
                aspectmode='data',
                # aspectratio=dict(x=1,y=1,z=1),
            )
        )
        fig.show()


    def generate_tikz_isosurfaces(
        self,
        prefix="tikz_iso",
        labels=(r"$r_x$", r"$r_y$", r"$r_z$"),
        view=(35, 25),
        opacity=(0.9, 0.3),
        light=(0.4, -0.5, 0.8),
        step_size=2,
        coord_scale=1e-3,
    ):
        """
        :param x1, x2, x3: 1D grid axes (uniformly spaced).
        :param PC: [len(x1), len(x2), len(x3)] density values.
        :param masses: credible levels, one surface each (innermost first).
        :param opacity: fill opacity per surface; outer surfaces should be
            transparent so that the inner ones show through.
        :param step_size: marching-cubes step; increase to get fewer triangles
            (faster compilation).
        :param coord_scale: factor applied to the vertex coordinates before
            writing (default 1e-3, e.g. m -> km); the density is unaffected.
            Update the axis labels to the new units.
        """
        from skimage.measure import marching_cubes
        x1 = self.x_grid[:, 0, 0]
        x2 = self.y_grid[0, :, 0]
        x3 = self.z_grid[0, 0, :]
        p0 = np.asarray(self.p_grid_prior).reshape(len(x1), len(x2), len(x3))
        pc = np.asarray(self.p_grid_post).reshape(len(x1), len(x2), len(x3))

        origin = np.array([x1[0], x2[0], x3[0]])
        spacing = (x1[1] - x1[0], x2[1] - x2[0], x3[1] - x3[0])
        light = np.asarray(light) / np.linalg.norm(light)

        plots, colormaps = [], []
        for s, density in enumerate([(p0, "p0"), (pc, "pc")]):
            p, sufix = density
            verts, faces, normals, _ = marching_cubes(
                p, mass_level(p, 0.9), spacing=spacing, step_size=step_size
            )
            verts = (verts + origin) * coord_scale
            # Lambert shading per vertex, in [0, 1]
            shade = 0.5 + 0.5 * np.abs(normals @ light)

            dat = f"{prefix}_{sufix}_vert.dat"
            tri = f"{prefix}_{sufix}_faces.dat"
            np.savetxt(dat, np.column_stack([verts, shade]),
                       header="x y z c", comments="", fmt="%.5g")
            np.savetxt(tri, faces, fmt="%d")

            c = COLORS[s % len(COLORS)]
            cmap = f"iso{s}"
            colormaps.append(
                rf"colormap={{{cmap}}}{{color(0)=({c}!60!black) color(1)=({c}!40!white)}},"
            )
            plots.append(
                rf"""\addplot3[patch, patch type=triangle, patch table={{{tri}}},
        shader=interp, colormap name={cmap}, point meta=\thisrow{{c}},
        point meta min=0, point meta max=1,
        opacity={opacity[min(s, len(opacity) - 1)]}, z buffer=sort, forget plot]
        table[x=x, y=y, z=z] {{{dat}}};
    \addlegendimage{{area legend, fill={c}!60}}
    \addlegendentry{{{int(round(100 * 0.9))}\,\%}}"""
            )
            print(f"    {int(100 * 0.9)}% surface: {len(faces)} triangles")

        # draw outer surfaces first so the inner ones are not hidden behind them
        tex = rf"""\begin{{tikzpicture}}
    \begin{{axis}}[
        view={{{view[0]}}}{{{view[1]}}},
        xlabel={{{labels[0]}}}, ylabel={{{labels[1]}}}, zlabel={{{labels[2]}}},
        {' '.join(colormaps)}
        legend style={{at={{(1.02,1)}}, anchor=north west, draw=none}},
        legend cell align=left,
    ]
    {chr(10).join(reversed(plots))}
    \end{{axis}}
    \end{{tikzpicture}}
    """

        tikz_path = get_run_directory() / "tikz"
        tikz_path.parent.mkdir(parents=True, exist_ok=True)

        with open(f"{tikz_path}/{prefix}.tex", "w") as f:
            f.write(tex)

        print(f"    generated LATEX file {tikz_path}/{prefix}.tex")



    def set_focus_3d(self, ax, center, l):
        """
        Center 3D plot around a point with symmetric limits.

        Parameters
        ----------
        ax : matplotlib 3D axis
        center : array-like (3,)
            [x, y, z] point to focus on
        l : float
            half-length of the viewing box
        """
        cx, cy, cz = center

        ax.set_xlim(cx - l, cx + l)
        ax.set_ylim(cy - l, cy + l)
        ax.set_zlim(cz - l, cz + l)

        ax.set_box_aspect([1, 1, 1])  # keep equal scaling


    def contour_color_maps(self, rgb,levels):
        # Create a red colormap with fading alpha
        n_levels = levels
        rgba = np.ones((n_levels, 4))
        rgba[:, 0] = rgb[0]   # Red
        rgba[:, 1] = rgb[1]   # Green
        rgba[:, 2] = rgb[2]   # Blue
        rgba[:, 3] = np.linspace(0.0, 0.5, n_levels)  # alpha from transparent to solid

        return ListedColormap(rgba)


    def save(self, plots_dir) -> None:

        if len(self._figs) == 0:
            return

        print(f"[PLT] saving plots in {plots_dir}")

        if len(self._save_as) != len(self._figs):
            raise ValueError(f"[PLT] number of plot names ({len(self._save_as)}) does not match number of figures ({len(self._figs)})")

        plot_path = get_run_directory() / "plots"
        plot_path.parent.mkdir(parents=True, exist_ok=True)

        for name, fig in zip(self._save_as, self._figs):
            fig.savefig(str(plot_path / name))
            plt.close(fig)


    def show(self) -> None:
        for fig in self._figs:
            fig.show()
        plt.show()
