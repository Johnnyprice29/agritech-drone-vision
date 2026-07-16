import gymnasium as gym
from gymnasium import spaces
import pybullet as p
import pybullet_data
import numpy as np

class AgritechDroneEnv(gym.Env):
    """
    Ambiente base PyBullet/Gymnasium per simulare un drone agricolo.
    Fornisce un'interfaccia standard per controllare il drone e ottenere 
    immagini dalla telecamera di bordo (da passare a YOLO).
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        # Azioni fittizie per ora: [spinta_x, spinta_y, spinta_z, imbardata]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        # Osservazione: L'immagine RGB dalla telecamera del drone (640x640 per YOLO)
        self.observation_space = spaces.Box(low=0, high=255, shape=(640, 640, 3), dtype=np.uint8)
        
        # Connessione a PyBullet
        self.client_id = p.connect(p.GUI if self.render_mode == "human" else p.DIRECT)
        
        self.drone_id = None
        self.plane_id = None
        self._setup_world()

    def _setup_world(self):
        p.resetSimulation(physicsClientId=self.client_id)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client_id)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)
        
        # Carica un piano (il nostro "campo" agricolo base)
        self.plane_id = p.loadURDF("plane.urdf", physicsClientId=self.client_id)
        
        # Simuliamo l'erba colorando il piano di verde
        p.changeVisualShape(self.plane_id, -1, rgbaColor=[0.2, 0.6, 0.2, 1.0], physicsClientId=self.client_id)
        
        # Carichiamo anche dei piccoli "alberi" o "colture" stilizzati
        for x in range(-5, 6, 2):
            for y in range(-5, 6, 2):
                p.loadURDF("cube.urdf", [x, y, 0.5], globalScaling=0.5, physicsClientId=self.client_id)
        
        # Carica il drone (usiamo una sfera o un cubo se non abbiamo il modello URDF del drone)
        start_pos = [0, 0, 5] # 5 metri d'altezza
        start_orientation = p.getQuaternionFromEuler([0, 0, 0])
        self.drone_id = p.loadURDF("sphere2.urdf", start_pos, start_orientation, globalScaling=0.5, physicsClientId=self.client_id)
        # Colore drone: rosso per contrasto
        p.changeVisualShape(self.drone_id, -1, rgbaColor=[0.8, 0.1, 0.1, 1.0], physicsClientId=self.client_id)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._setup_world()
        observation = self._get_camera_image()
        info = {}
        return observation, info

    def step(self, action):
        # Mappatura super semplificata dell'azione in forza fisica sul drone
        force = [action[0]*10, action[1]*10, action[2]*10 + 9.81*1.0] # Compensa gravita approssimativamente
        p.applyExternalForce(self.drone_id, -1, force, [0,0,0], p.WORLD_FRAME, physicsClientId=self.client_id)
        
        # Avanza la simulazione di un passo
        p.stepSimulation(physicsClientId=self.client_id)
        
        observation = self._get_camera_image()
        reward = 0.0 # Placeholder per futuri addestramenti RL
        terminated = False
        truncated = False
        info = {}
        
        return observation, reward, terminated, truncated, info

    def _get_camera_image(self):
        """Ottiene l'immagine RGB dalla telecamera orientata verso il basso dal drone."""
        pos, ori = p.getBasePositionAndOrientation(self.drone_id, physicsClientId=self.client_id)
        
        width, height = 640, 640
        # Telecamera monta sul drone e punta verso il basso (-Z globale)
        camera_eye = [pos[0], pos[1], pos[2]]
        camera_target = [pos[0], pos[1], 0] 
        camera_up = [0, 1, 0]
        
        view_matrix = p.computeViewMatrix(camera_eye, camera_target, camera_up)
        projection_matrix = p.computeProjectionMatrixFOV(fov=60.0, aspect=1.0, nearVal=0.1, farVal=100.0)
        
        # Render dell'immagine
        _, _, rgb_img, _, _ = p.getCameraImage(width, height, view_matrix, projection_matrix, 
                                               renderer=p.ER_BULLET_HARDWARE_OPENGL,
                                               physicsClientId=self.client_id)
        
        # rgb_img e' RGBA (width, height, 4) in formato uint8
        rgb_array = np.reshape(rgb_img, (height, width, 4))
        rgb_array = rgb_array[:, :, :3] # Prendi solo RGB, scarta Alpha
        
        return rgb_array

    def close(self):
        p.disconnect(physicsClientId=self.client_id)
