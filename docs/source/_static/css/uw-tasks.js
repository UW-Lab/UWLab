// Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
// All Rights Reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

// Registered UW Lab tasks shown in the environment browser (docs/source/overview/environments.rst).
// Keep the IDs in sync with the gym.register calls in source/uwlab_tasks; list them with
// ./uwlab.sh -p scripts/environments/list_envs.py.
(function () {
  const HF = "https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/68f98b0ed9bd2b22a36766ad0c7cf9e51545617d/Policies";
  const RSL_TRAIN = "scripts/reinforcement_learning/rsl_rl/train.py";
  const RSL_PLAY = "scripts/reinforcement_learning/rsl_rl/play.py";
  const NIST_TRAIN = "scripts_v2/nist/train.py";
  const img = (path) => "_static/" + path;  // docs/source/_static/tasks is a static path

  const tasks = [];
  const add = (t) => tasks.push(Object.assign({ trainScript: RSL_TRAIN, playScript: RSL_PLAY, trainArgs: [] }, t));

  // OmniReset: point-cloud PPO experts on the UR7e (Newton + MuJoCo Warp).
  const omni = [
    ["Peg", "Peg Insertion", "Insert a square peg into its hole.", "omnireset_peg_insert.jpg", "peg"],
    ["Leg", "Leg Twisting", "Insert and twist a leg into a furniture table top.", "omnireset_fbleg_screw.jpg", "leg"],
    ["Drawer", "Drawer Assembly", "Slide a drawer bottom into the drawer box.", "omnireset_drawer_assemble.jpg", "drawer"],
    ["Cube", "Cube Stacking", "Stack one cube on another in a target orientation.", "omnireset_cube_stack.jpg", "cube"],
    ["Cupcake", "Cupcake on Plate", "Place a cupcake at a target pose on a plate.", "omnireset_cupcake_on_plate.jpg", "cupcake"],
    ["Rectangle", "Rectangle on Wall", "Reorient a rectangle and place it against a wall.", "omnireset_rectangle_reorientation.jpg", "rectangle"],
  ];
  for (const [key, name, desc, image, hf] of omni) {
    add({
      id: `UW-OmniReset-${key}-Ur7e-v0`, name, desc, image: img("manipulation/" + image),
      category: "Manipulation", group: "OmniReset", robot: "UR7e", physics: "Newton",
      policy: "PPO expert", doc: "source/publications/omnireset/rl_training.html",
      trainArgs: ["--num_envs 4096"], checkpoint: `${HF}/OmniReset/state_based_experts/${hf}/model.pt`,
    });
  }
  // SGS: NIST assembly tasks with Success-Guided Sampling (Newton + MuJoCo Warp).
  const nist = [
    ["Rod-Insert", "Rod Insertion", "Insert a cylindrical rod into the NIST board.", "sgs_rod.png", "rod"],
    ["Rectangular-Peg-Insert", "Rectangular Peg Insertion", "Insert a rectangular peg into the NIST board.", "sgs_rectangular-peg.png", "rectangular_peg"],
    ["Waterproof-Insert", "Waterproof Insertion", "Assemble the waterproof connector.", "sgs_waterproof.png", "waterproof"],
    ["BNC-Insert", "BNC Insertion", "Assemble the BNC connector.", "sgs_bnc.png", "bnc"],
    ["Gear-Mesh", "Gear Mesh", "Mesh the medium gear with its neighbours.", "sgs_gear-mesh.png", "gear"],
    ["Nut-Thread", "Nut Threading", "Thread the nut onto the bolt.", "sgs_nut-and-bolt.png", "nut"],
  ];
  for (const [key, name, desc, image, hf] of nist) {
    add({
      id: `UW-${key}-Ur7e-v0`, name, desc, image: img("manipulation/" + image), category: "Manipulation",
      group: "SGS (NIST)", robot: "UR7e", physics: "Newton", policy: "PPO expert",
      doc: "source/publications/sgs/index.html", trainScript: NIST_TRAIN,
      trainArgs: ["--num_envs 4096"],
      // play at full gravity: the 0 -> 1 g curriculum state is not stored in the checkpoints
      playArgs: ["env.curriculum.gravity=null",
                 '"env.events.variable_gravity.params.gravity_distribution_params=[[0.0,0.0,-9.81],[0.0,0.0,-9.81]]"'],
      checkpoint: `${HF}/NIST/state_based_experts/${hf}/model.pt`,
    });
  }
  // Goal tracking (PhysX).
  const trackGoal = [
    ["UW-Track-Goal-Ur5-IkAbs-v0", "UR5", "Absolute IK", "ur5_track_goal.jpg"],
    ["UW-Track-Goal-Ur5-JointPos-v0", "UR5", "Joint position", "ur5_track_goal.jpg"],
    ["UW-Track-Goal-Tycho-IkAbs-v0", "Tycho", "Absolute IK", "tycho_track_goal.jpg"],
    ["UW-Track-Goal-Tycho-IkDel-v0", "Tycho", "Delta IK", "tycho_track_goal.jpg"],
    ["UW-Track-Goal-Tycho-JointPos-v0", "Tycho", "Joint position", "tycho_track_goal.jpg"],
  ];
  for (const [id, robot, action, image] of trackGoal) {
    add({
      id, name: `${robot} Goal Tracking`, desc: `Track end-effector pose goals with the ${robot} (${action.toLowerCase()} actions).`,
      image: img("manipulation/" + image), category: "Manipulation", group: "Goal tracking", robot, physics: "PhysX",
      policy: "PPO", trainArgs: ["--num_envs 4096"],
    });
  }

  // Locomotion (PhysX).
  const terrain = (id, robot, terrainName, image, group) => add({
    id, name: `${robot}: ${terrainName}`, desc: `Track a position command on ${terrainName.toLowerCase()} terrain with ${robot}.`,
    image: img("locomotion/" + image), category: "Locomotion", group, robot, physics: "PhysX", policy: "PPO",
    trainArgs: [],
  });
  for (const [suffix, label, image] of [
    ["Gap", "Gap", "spot_gap.jpg"], ["Pit", "Pit", "spot_pit.jpg"], ["Inv-Slope", "Inverse slope", "spot_slope.jpg"],
    ["Extreme-Stair", "Extreme stair", "spot_flat.jpg"], ["Square-Obstacle", "Square obstacle", "spot_obstacle.jpg"],
    ["Advance-Skills", "Mixed advanced-skills", "spot_flat.jpg"],
  ]) {
    terrain(`UW-Position-${suffix}-Spot-v0`, "Spot", label, image, "Advanced skills");
  }
  for (const [suffix, label, image] of [
    ["Gap", "Gap", "spot_gap.jpg"], ["Pit", "Pit", "spot_pit.jpg"], ["Inv-Slope", "Inverse slope", "spot_slope.jpg"],
    ["Extreme-Stair", "Extreme stair", "spot_flat.jpg"], ["Square-Obstacle", "Square obstacle", "spot_obstacle.jpg"],
    ["Irregular-Obstacle", "Irregular obstacle", "spot_obstacle.jpg"], ["Advance-Skills", "Mixed advanced-skills", "spot_flat.jpg"],
  ]) {
    terrain(`UW-Position-${suffix}-Arm-Spot-v0`, "Spot with arm", label, image, "Advanced skills");
  }
  for (const [robotKey, robot, image] of [
    ["Spot", "Spot", "spot_stepping_stone.jpg"], ["Arm-Spot", "Spot with arm", "spot_stepping_stone.jpg"],
    ["Anymal-D", "ANYmal-D", "anymal_d_rough.jpg"],
  ]) {
    terrain(`UW-Position-Stepping-Stone-${robotKey}-v0`, robot, "Stepping stone", image, "Risky terrains");
    terrain(`UW-Position-Stepping-Beam-${robotKey}-v0`, robot, "Stepping beam", image, "Risky terrains");
    terrain(`UW-Position-Balance-Beam-${robotKey}-v0`, robot, "Balance beam", image, "Risky terrains");
  }
  terrain("UW-Position-Stepping-Stone-Anymal-C-v0", "ANYmal-C", "Stepping stone", "anymal_c_rough.jpg", "Risky terrains");
  for (const [id, robot, ground, image] of [
    ["UW-Velocity-Flat-Spot-v0", "Spot", "flat", "spot_flat.jpg"],
    ["UW-Velocity-Rough-Spot-v0", "Spot", "rough", "spot_flat.jpg"],
    ["UW-Velocity-Flat-Arm-Spot-v0", "Spot with arm", "flat", "spot_flat.jpg"],
    ["UW-Velocity-Rough-Arm-Spot-v0", "Spot with arm", "rough", "spot_flat.jpg"],
    ["UW-Velocity-Flat-Anymal-C-v0", "ANYmal-C", "flat", "anymal_c_flat.jpg"],
    ["UW-Velocity-Rough-Anymal-C-v0", "ANYmal-C", "rough", "anymal_c_rough.jpg"],
  ]) {
    add({
      id, name: `${robot}: velocity (${ground})`, desc: `Track a base-velocity command on ${ground} terrain with ${robot}.`,
      image: img("locomotion/" + image), category: "Locomotion", group: "Velocity", robot, physics: "PhysX",
      policy: "PPO", trainArgs: [],
    });
  }

  // Classic control: Isaac Lab's own tasks, which run through the same scripts.
  const classicDesc = { Ant: "Run forward with the MuJoCo ant.", Humanoid: "Run forward with the MuJoCo humanoid." };
  for (const [id, name, image] of [
    ["Isaac-Ant", "Ant", "ant.jpg"],
    ["Isaac-Ant-Direct", "Ant (direct)", "ant.jpg"],
    ["Isaac-Humanoid-Direct", "Humanoid (direct)", "humanoid.jpg"],
    ["Isaac-Cartpole", "Cartpole", "cartpole.jpg"],
    ["Isaac-Cartpole-Direct", "Cartpole (direct)", "cartpole.jpg"],
  ]) {
    const robot = name.split(" ")[0];
    add({
      id, name, desc: classicDesc[robot] || "Balance a pole on a cart.",
      image: img("classic/" + image), category: "Classic", group: "Classic control", robot,
      policy: "PPO",
    });
  }

  window.UW_TASKS = tasks;
})();
