import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter


class OrbitTransferPlotter:

    def __init__(self, sat_kepler_seq, debris_kepler_seq=None, dt_minutes=10):

        self.sat_seq = np.asarray(sat_kepler_seq)
        self.debris_seq = None if debris_kepler_seq is None else np.asarray(debris_kepler_seq)
        self.dt_minutes = dt_minutes

    # Rotation matrix PQW -> ECI

    def rotation_matrix(self, RAAN, inc, argp):

        R3_W = np.array([[np.cos(RAAN), -np.sin(RAAN), 0], [np.sin(RAAN),  np.cos(RAAN), 0],[0, 0, 1]])
        R1_i = np.array([[1, 0, 0],[0, np.cos(inc), -np.sin(inc)],[0, np.sin(inc),  np.cos(inc)]])
        R3_w = np.array([[np.cos(argp), -np.sin(argp), 0],[np.sin(argp),  np.cos(argp), 0],[0, 0, 1]])
        
        return R3_W @ R1_i @ R3_w

    # Kepler -> Cartesian
    def kepler_to_cartesian(self, a, e, inc, RAAN, argp, theta):

        r = a * (1 - e**2) / (1 + e*np.cos(theta))
        r_pqw = np.array([r*np.cos(theta), r*np.sin(theta), 0])

        return self.rotation_matrix(RAAN, inc, argp) @ r_pqw

    def generate_orbit(self, a, e, inc, RAAN, argp):

        nu = np.linspace(0, 2*np.pi, 180)
        r = a * (1-e**2)/(1+e*np.cos(nu))
        xyz = np.vstack((r*np.cos(nu),r*np.sin(nu),np.zeros_like(r)))

        return self.rotation_matrix(RAAN, inc, argp) @ xyz


    def format_time(self, frame):

        minutes = frame*self.dt_minutes

        d = minutes // (24*60)
        h = (minutes % (24*60)) // 60
        m = minutes % 60

        if d > 0:
            return f"{int(d)} d {int(h)} h {int(m)} min"

        return f"{int(h)} h {int(m)} min"


    def animate(self, filename="orbit_transfer.mp4"):

        a0,e0,i0,raan0,argp0,_ = self.sat_seq[0]
        af,ef,if_,raanf,argpf,_ = self.sat_seq[-1]

        orbit0 = self.generate_orbit(a0,e0,i0,raan0,argp0)
        orbitf = self.generate_orbit(af,ef,if_,raanf,argpf)

        if self.debris_seq is not None:
            ad,ed,id_,raand,argpd,_ = self.debris_seq[0]
            orbitd = self.generate_orbit(ad,ed,id_,raand,argpd)

        fig = plt.figure(figsize=(8,8))
        ax = fig.add_subplot(111, projection="3d")

        ax.plot(*orbit0, "--", lw=1.2, label="Initial orbit")
        ax.plot(*orbitf, lw=1.5, label="Final orbit")

        if self.debris_seq is not None:
            ax.plot(*orbitd, ":", lw=1.2, label="Debris orbit")

        sat_point, = ax.plot([], [], [], "bo", ms=6)
        debris_point, = ax.plot([], [], [], "ro", ms=6)

        txt = ax.text2D(0.03, 0.96, "", transform=ax.transAxes)

        # Earth
        Re = 6371e3

        u = np.linspace(0,2*np.pi,30)
        v = np.linspace(0,np.pi,30)

        x = Re*np.outer(np.cos(u),np.sin(v))
        y = Re*np.outer(np.sin(u),np.sin(v))
        z = Re*np.outer(np.ones_like(u),np.cos(v))

        ax.plot_surface( x,y,z, alpha=0.25, linewidth=0)
        max_radius = max( np.max(np.abs(orbit0)), np.max(np.abs(orbitf)))

        if self.debris_seq is not None:
            max_radius = max(max_radius, np.max(np.abs(orbitd)))

        ax.set_xlim(-max_radius,max_radius)
        ax.set_ylim(-max_radius,max_radius)
        ax.set_zlim(-max_radius,max_radius)

        ax.set_box_aspect([1,1,1])

        ax.legend()

        if self.debris_seq is not None:

            offset = 571

        def update(frame):

            a,e,i,raan,argp,nu = self.sat_seq[frame]

            r = self.kepler_to_cartesian(a,e,i,raan,argp,nu)

            sat_point.set_data([r[0]],[r[1]])
            sat_point.set_3d_properties([r[2]])
            if self.debris_seq is not None:

                if frame >= offset and frame <= offset + len(self.debris_seq)-1:
                    
                    debris_point.set_visible(True)
                    idx = frame-offset
                    print(frame)
                    a,e,i,raan,argp,nu = self.debris_seq[idx]
                    r = self.kepler_to_cartesian(a,e,i,raan,argp,nu)

                    debris_point.set_data([r[0]],[r[1]])
                    debris_point.set_3d_properties([r[2]])

                else:
                    debris_point.set_visible(False)
        

            txt.set_text(self.format_time(frame))

            return sat_point, debris_point, txt

        ani = FuncAnimation(fig,update,frames=len(self.sat_seq),interval=40,blit=False)
        writer = FFMpegWriter(fps=25,bitrate=1800)
        ani.save(filename, writer=writer)

        plt.close(fig)