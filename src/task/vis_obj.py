import numpy as np
import os
from glob import glob
import logging
import multiprocessing

import trimesh
import open3d as o3d
from util.hand_util import RobotKinematics

DexGraspBench_dir = "/media/ducthan/376b23a1-5a02-4960-b3ca-24b2fcef8f891/MUJOCO/MJ_GRASP/DexGraspBench/"


def o3d_mesh(tm: trimesh.Trimesh):
    # 1. Extract vertices & faces as numpy arrays
    verts = np.asarray(tm.vertices)
    faces = np.asarray(tm.faces)

    # 2. Make an Open3D mesh
    o3d_mesh = o3d.geometry.TriangleMesh(
        vertices=o3d.utility.Vector3dVector(verts),
        triangles=o3d.utility.Vector3iVector(faces)
    )

    # 3. (Optional) Compute normals so shading looks nice
    o3d_mesh.compute_vertex_normals()

    # 4. Color vertices
    o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(np.asarray(tm.visual.vertex_colors)[:, :3] / 255.0)

    return o3d_mesh


def _single_visd(params):
    data_path, data_folder, configs = (
        params[0],
        params[1],
        params[2],
    )
    task_config = configs.task

    out_path = (
        data_path.replace(data_folder, configs.vobj_dir)
        .replace(".npy", "")
        .replace(".yaml", "")
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    grasp_data = np.load(data_path, allow_pickle=True).item()
    hand_xml_path = configs.hand.xml_path if os.path.isabs(configs.hand.xml_path) else \
        f"{DexGraspBench_dir}/{configs.hand.xml_path}"
    hand_fk = RobotKinematics(hand_xml_path)

    # Visualize hand
    hand_o3d_meshes = {}
    for data_name in task_config.data_type:
        hand_o3d_meshes[data_name] = []
        all_qpos = grasp_data[f"{data_name}_qpos"]
        all_qpos = all_qpos[None] if len(all_qpos.shape) == 1 else all_qpos

        for i in range(all_qpos.shape[0]):
            if configs.hand.mocap:
                hand_pose = all_qpos[i, :7]
                hand_qpos = all_qpos[i, 7:]
            else:
                hand_pose = np.array([0.0, 0, 0, 1, 0, 0, 0])
                hand_qpos = all_qpos[i]

            hand_fk.forward_kinematics(hand_qpos)
            visual_mesh = hand_fk.get_posed_meshes(hand_pose)
            hand_o3d_meshes[data_name].append(o3d_mesh(visual_mesh))
            # visual_mesh.export(f"{out_path}_{data_name}_{i}.obj")

    # Visualize object
    obj_path = os.path.join(grasp_data["obj_path"], "mesh/simplified.obj")
    if not os.path.isabs(obj_path):
        obj_path = f"{DexGraspBench_dir}/{obj_path}"
    if not os.path.exists(obj_path):
        obj_path = obj_path.replace("objaverse", "objaverse_5k")
    obj_tm = trimesh.load(obj_path, force="mesh")
    obj_tm.vertices *= grasp_data["obj_scale"]
    rotation_matrix = trimesh.transformations.quaternion_matrix(
        grasp_data["obj_pose"][3:]
    )
    rotation_matrix[:3, 3] = grasp_data["obj_pose"][:3]
    obj_tm.apply_transform(rotation_matrix)
    # obj_tm.export(f"{out_path}_obj.obj")

    logging.info(f"Save to {os.path.dirname(out_path)}")

    # Visualize hand + obj
    obj_o3d_mesh = o3d_mesh(obj_tm)
    for _, hand_o3d_ms in hand_o3d_meshes.items():
        for hand_o3d_m in hand_o3d_ms:
            o3d.visualization.draw_geometries([obj_o3d_mesh, hand_o3d_m])
    return


def task_vobj(configs):
    grasp_lst = glob(os.path.join(configs.grasp_dir, "**/*.npy"), recursive=True)
    succ_lst = glob(os.path.join(configs.succ_dir, "**/*.npy"), recursive=True)
    eval_lst = glob(os.path.join(configs.eval_dir, "**/*.npy"), recursive=True)
    logging.info(
        f"Find {len(grasp_lst)} grasp data in {configs.grasp_dir}, {len(eval_lst)} evaluated, and {len(succ_lst)} succeeded in {configs.save_dir}"
    )

    if configs.task.vis_type == "succ":
        data_folder = configs.succ_dir
        input_file_lst = succ_lst
    elif configs.task.vis_type == "fail":
        data_folder = configs.eval_dir
        input_file_lst = list(
            set(eval_lst).difference(
                set([p.replace(configs.succ_dir, configs.eval_dir) for p in succ_lst])
            )
        )
    elif configs.task.vis_type == "raw":
        data_folder = configs.grasp_dir
        input_file_lst = grasp_lst
    else:
        raise NotImplementedError

    input_file_lst = sorted(input_file_lst)
    if configs.task.max_num > 0 and len(input_file_lst) > configs.task.max_num:
        input_file_lst = np.random.permutation(input_file_lst)[: configs.task.max_num]

    logging.info(f"Visualize {len(input_file_lst)} grasp")

    iterable_params = [(inp, data_folder, configs) for inp in input_file_lst]

    with multiprocessing.Pool(processes=configs.n_worker) as pool:
        result_iter = pool.imap_unordered(_single_visd, iterable_params)
        results = list(result_iter)

    logging.info(f"Finish visualization with OBJ")

    return
