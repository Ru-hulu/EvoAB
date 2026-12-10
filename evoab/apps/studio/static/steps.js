// EvoAB Studio v2 — Semantic step timeline projection & deep inspection modals.
"use strict";

(function () {
  const OBSERVE_TOOLS = new Set([
    "capture_scene", "view_env_state", "get_robot_status", "locate",
    "tool_status",
  ]);
  const ACT_TOOLS = new Set(["move", "set_gripper", "grasp", "release", "hold", "actor_act", "wait_for_tool", "cancel_tool"]);

  function nearestDirectImages(trace, targetStep) {
    const frames = trace.frames || [];
    let best = null;
    for (const f of frames) {
      if (f.images && Object.keys(f.images).length) {
        if (f.step <= targetStep) best = f;
        else if (!best) { best = f; break; }
      }
    }
    return best ? Object.values(best.images) : [];
  }

  function nearestAgentImages(trace, targetTime) {
    const frames = trace.frames || [];
    if (!frames.length) return [];
    let best = frames[0];
    for (const f of frames) {
      if (targetTime != null && f.t <= targetTime + 0.5) best = f;
      else if (targetTime != null) break;
    }
    return best?.cameras ? Object.values(best.cameras) : [];
  }

  function formatVec(values, digits = 3) {
    if (!Array.isArray(values) || !values.length) return "—";
    return `[${values.map((v) => (typeof v === "number" ? v.toFixed(digits) : String(v))).join(", ")}]`;
  }

  function shortAttemptReason(attempt) {
    if (attempt.error) {
      const msg = String(attempt.error).replace(/\s+/g, " ").trim();
      return msg.length > 76 ? `${msg.slice(0, 75)}…` : msg;
    }
    const map = {
      error: "接口请求出错",
      tool_calls: "返回工具调用",
      stop: "正常结束",
      length: "输出被截断（length）",
      content_filter: "内容过滤",
    };
    return map[attempt.finish_reason] || attempt.finish_reason || "完成";
  }

  function toolSummaryLine(call) {
    const args = call.arguments && typeof call.arguments === "object" ? call.arguments : {};
    const name = call.name || "tool";
    if (name === "locate") {
      const target = args.query || args.target || args.object || args.label || "";
      return target ? `locate · 定位「${target}」` : "locate · 定位目标物体";
    }
    if (name === "capture_scene") return "capture_scene · 采集多视角画面与本体状态";
    if (name === "view_env_state") return "view_env_state · 读取环境与关节状态";
    if (name === "get_robot_status") return "get_robot_status · 读取机械臂实时状态";
    if (name === "wait_for_tool") return "wait_for_tool · 等待后台机器人动作完成";
    if (name === "tool_status") return "tool_status · 查询后台动作进度";
    if (name === "cancel_tool") return "cancel_tool · 取消后台机器人动作";
    if (name === "move") {
      const pos = args.position || args.target_position || args.pos;
      const g = args.gripper != null ? ` · 夹爪 ${args.gripper}` : "";
      if (Array.isArray(pos)) return `move · 移至 ${formatVec(pos, 3)}${g}`;
      return `move · 机械臂移动${g}`;
    }
    if (name === "set_gripper") {
      const targets = Array.isArray(args.targets) ? args.targets : [];
      const summary = targets.map((t) => `${t.arm || "arm"}:${t.gripper ?? (t.gripper_opening_m != null ? `${t.gripper_opening_m}m` : "?")}`).join(", ");
      return summary ? `set_gripper · 夹爪控制 (${summary})` : "set_gripper · 夹爪控制";
    }
    if (name === "grasp") return "grasp · 闭合夹爪抓取";
    if (name === "release") return "release · 张开夹爪释放";
    if (name === "hold") return `hold · 保持当前位姿${args.steps ? ` (${args.steps} 步)` : ""}`;
    if (name === "actor_act") {
      const rawSub = args.instruction ?? args.subgoal ?? args.goal ?? "";
      const sub = String(rawSub).trim();
      return sub ? `actor_act · ${sub.slice(0, 44)}` : "actor_act · 执行底层动作策略";
    }
    if (name === "run_program") {
      const n = (call.nested || []).length;
      return n ? `run_program · 运行控制脚本 · 含 ${n} 次机器人调用` : "run_program · 运行控制脚本";
    }
    if (name === "finish") {
      const status = args.status || (args.success === false ? "failed" : "success");
      return `finish(${status}) · 提交任务结果`;
    }
    return name;
  }

  function buildRobotFacts(robot) {
    if (!robot) return [];
    const facts = [];
    if (robot.steps_executed != null) facts.push({ k: "执行步数", v: `${robot.steps_executed} 步` });
    if (robot.native_steps != null) facts.push({ k: "累计步数", v: `${robot.native_steps}` });
    if (robot.pose_reached != null) {
      facts.push({ k: "到达目标", v: robot.pose_reached ? "是" : "否", tone: robot.pose_reached ? "ok" : "warn" });
    }
    if (robot.stop_reason) facts.push({ k: "停止原因", v: String(robot.stop_reason) });
    if (robot.error) facts.push({ k: "错误", v: String(robot.error).slice(0, 80), tone: "err" });
    return facts;
  }

  function buildRobotKV(call) {
    const kv = [];
    const args = call.arguments && typeof call.arguments === "object" ? call.arguments : {};
    const robot = call.robot || {};
    if (args.query || args.target || args.object) kv.push(["目标对象", String(args.query || args.target || args.object)]);
    if (Array.isArray(args.position || args.target_position)) {
      kv.push(["目标位姿", formatVec(args.position || args.target_position, 3)]);
    }
    for (const [armName, fb] of Object.entries(robot.arm_feedback || {})) {
      if (fb?.position_error_m != null) {
        kv.push([armName === "default" ? "位置误差" : `${armName} 误差`, `${(fb.position_error_m * 1000).toFixed(1)} mm`]);
      }
      if (fb?.actual_position) {
        kv.push([armName === "default" ? "实测位置" : `${armName} 实测`, formatVec(fb.actual_position, 3)]);
      }
    }
    for (const [armName, arm] of Object.entries(robot.arms || {})) {
      if (arm?.position && !kv.some(([k]) => k.includes("实测"))) {
        kv.push([armName === "default" ? "末端位置" : `${armName} 末端`,
          `${formatVec(arm.position, 3)}${arm.gripper != null ? ` · 夹爪 ${Number(arm.gripper).toFixed(2)}` : ""}`]);
      }
    }
    if (call.queue_wait_s != null && call.queue_wait_s > 0.01) {
      kv.push(["排队等待", secsShort(call.queue_wait_s)]);
    }
    if (!kv.length && Object.keys(args).length && args.script == null) {
      const compact = Object.entries(args).slice(0, 4).map(([k, v]) =>
        [k, typeof v === "string" ? (v.length > 100 ? `${v.slice(0, 99)}…` : v) : JSON.stringify(v)]);
      kv.push(...compact);
    }
    return kv;
  }

  // ── Direct Control projection ────────────────────────────────────────────
  function projectDirectTimeline(run, trace) {
    const items = [];
    const policy = trace.policy || {};
    const calls = trace.calls || [];
    const firstArm = (policy.arms || []).length > 1 ? (Stage.arm || policy.arms[0]) : null;
    const isJoint = policy.representation === "joint" || (policy.columns || [])[0]?.startsWith("j");

    // 1. Startup item
    const startupKV = [
      ["动作表示", ({ abs_eef: "末端绝对位姿 (abs_eef)", delta_eef: "末端增量 (delta_eef)" })[policy.representation] || policy.representation_label || "Direct"],
      ["动作块长度", Array.isArray(policy.horizon) ? policy.horizon.join("–") + " 步" : "—"],
      ["历史窗口", policy.history_length ? `${policy.history_length} 帧 · 步长 ${policy.history_stride || 1}` : "—"],
      ["控制频率", policy.control_hz ? `${policy.control_hz} Hz` : "—"],
    ];
    if (run.custom_instruction) startupKV.unshift(["指令来源", "用户自定义（--instruction）"]);
    items.push({
      id: "d-start",
      timeSep: trace.t0 ? fmtHourMin(trace.t0) : null,
      kind: "step",
      work: false,
      icon: "bell",
      stepNum: 0,
      summary: `启动 ${runTarget(run)} 场景容器${run.custom_instruction ? "，注入自定义指令" : ""}`,
      meta: policy.control_hz ? `${policy.control_hz} Hz` : null,
      detail: {
        kv: startupKV,
        actions: [
          { label: "查看完整提示词", onClick: () => openFileModal(run, "direct/prompt.md") },
          { label: "策略配置", onClick: () => openFileModal(run, "direct/policy.json") },
        ],
      },
    });

    // 2. Each inference call
    calls.forEach((c, idx) => {
      const executed = c.executed || [];
      const repairs = Math.max(0, (c.output_attempts || 1) - 1);
      const badge = c.safe_hold
        ? { text: "原地保持", tone: "red" }
        : (!executed.length && c.error)
          ? { text: "推理失败", tone: "red" }
          : repairs > 0
            ? { text: `自动修复 ${repairs} 次`, tone: "warn" }
            : c.safety_clamped
              ? { text: "安全限幅", tone: "warn" }
              : null;

      const facts = [
        { k: "动作步数", v: executed.length ? `${executed.length} 步 (${c.start_step}→${c.end_step})` : "未执行", tone: executed.length ? "" : "err" },
        { k: "API 耗时", v: secsShort(c.api_latency_s) },
        { k: "物理执行", v: secsShort(c.execution_s) },
      ];
      if (c.usage?.total_tokens != null) facts.push({ k: "Tokens", v: fmtTokens(c.usage.total_tokens) });
      if (c.safety_clamped) facts.push({ k: "安全限幅", v: "触发幅度限制", tone: "warn" });
      if (c.safe_hold) facts.push({ k: "原地保持", v: "无合法动作块", tone: "err" });

      const attempts = (c.attempts || []).map((a, aIdx) => {
        const isLast = aIdx === (c.attempts || []).length - 1;
        const ok = !a.error && a.finish_reason !== "error" && (isLast ? executed.length > 0 : false);
        const text = a.error || a.finish_reason === "error"
          ? `尝试 ${a.attempt} · ${shortAttemptReason(a)}`
          : ok
            ? `尝试 ${a.attempt} · 通过校验并执行 ${executed.length} 步动作块`
            : `尝试 ${a.attempt} · ${shortAttemptReason(a)}`;
        return { tone: (a.error || a.finish_reason === "error") ? "err" : ok ? "ok" : "", text, dur: secsShort(a.latency_s) };
      });

      const execByRow = new Map(executed.map((e) => [e.row, e]));
      const targets = c.targets || [];
      let table = null;
      if (!isJoint && targets.length) {
        const rows = targets.map((rawTarget, rIdx) => {
          const t = firstArm ? rawTarget?.[firstArm] : rawTarget;
          if (!Array.isArray(t) || t.length < 3) return null;
          const e = execByRow.get(rIdx);
          const m = (firstArm ? e?.measured?.arms?.[firstArm] : e?.measured)?.ee_pos;
          const errMm = m ? Math.hypot(t[0] - m[0], t[1] - m[1], t[2] - m[2]) * 1000 : null;
          return {
            step: e ? e.step : `r${rIdx + 1}`,
            x: Number(t[0]).toFixed(3),
            y: Number(t[1]).toFixed(3),
            z: Number(t[2]).toFixed(3),
            g: t[7] != null ? Number(t[7]).toFixed(2) : "—",
            err: errMm != null ? `${errMm.toFixed(1)}mm` : "—",
            clamped: Boolean(c.clamped?.[rIdx]),
          };
        }).filter(Boolean);
        if (rows.length) table = { headers: ["Step", "X (m)", "Y (m)", "Z (m)", "Grip", "误差"], rows };
      }

      const thumbs = nearestDirectImages(trace, c.end_step ?? c.start_step ?? 0);
      items.push({
        id: `d-call-${c.index}`,
        kind: "step",
        work: false,
        icon: "bolt",
        gutterTone: c.safe_hold || (!executed.length && c.error) ? "red" : "accent",
        stepNum: c.end_step ?? c.start_step ?? 0,
        lead: `推理 #${c.index}`,
        tail: executed.length
          ? ` · ${c.tool || "action"} · 执行 ${executed.length} 步 (${c.start_step}→${c.end_step})`
          : ` · 推理未执行 (${c.error ? "异常" : "空动作"})`,
        meta: secsShort(c.api_latency_s),
        badge,
        note: c.note ? `"${c.note}"` : (c.error ? String(c.error).slice(0, 96) : null),
        detail: {
          facts,
          attempts: attempts.length ? attempts : null,
          table,
          thumbs: thumbs.slice(0, 3),
          actions: [
            { label: "完整请求与回复", onClick: () => openInferenceModal(run, trace, idx) },
          ],
        },
      });

      const next = calls[idx + 1];
      if (next) {
        const obs = (next.observed_steps || []).join(", ");
        items.push({
          id: `d-wait-${c.index}`,
          kind: "step",
          work: true,
          icon: "clock",
          stepNum: next.start_step ?? c.end_step ?? 0,
          summary: obs ? `采集历史窗口帧 [${obs}] 并等待模型推理` : "等待下一轮视觉闭环推理",
          meta: `物理 ${secsShort(c.execution_s)} · 等待 ${secsShort(next.api_latency_s)}`,
        });
      }
    });

    // 3. Ending milestone & VLM verification card
    if (trace.ending) {
      const chain = trace.ending.chain || [];
      const v = trace.ending.verification;
      if (v && ((v.status === "completed" && v.backend === "vlm") || v.status === "failed")) {
        items.push({
          id: "d-verdict",
          kind: "verdict",
          work: false,
          icon: "shield",
          gutterTone: v.result === "success" ? "green" : v.status === "failed" ? "red" : "amber",
          stepNum: trace.totals?.steps ?? 0,
          verification: v,
        });
      }
      items.push({
        id: "d-end",
        timeSep: trace.t_end ? fmtHourMin(trace.t_end) : null,
        kind: "post",
        work: false,
        icon: "flag",
        gutterTone: run.status === "success" ? "green" : run.status === "error" ? "red" : "amber",
        stepNum: trace.totals?.steps ?? 0,
        dest: "运行摘要",
        preview: chain.join("\n") || "运行已结束。",
      });
    } else if (trace.live) {
      items.push({
        id: "d-live",
        kind: "status",
        work: false,
        icon: "clock",
        gutterTone: "accent",
        summary: `运行中 · 已完成 ${calls.length} 轮推理 · ${trace.totals?.steps || 0} 控制步`,
      });
    }
    return items;
  }

  // ── Agent Runs projection (tools & code & teams) ─────────────────────────
  function projectAgentTimeline(run, trace) {
    const items = [];
    const callsById = new Map((trace.calls || []).map((c) => [c.call_id, c]));
    const rounds = trace.rounds || [];
    const stages = trace.stages || [];
    const files = [];
    const stageKV = [];
    for (const s of stages) {
      if (s.files?.length) files.push(...s.files);
      if (s.file) files.push(s.file);
      if (s.at != null) stageKV.push([s.title, s.end ? secsShort(s.end - s.at) : "已就绪"]);
    }
    const uniqueFiles = [...new Set(files)];
    const toolCount = rounds[0]?.context?.tools;

    items.push({
      id: "a-start",
      timeSep: trace.t0 ? fmtHourMin(trace.t0) : null,
      kind: "step",
      work: false,
      icon: "bell",
      timeAt: trace.t0,
      summary: `启动 ${runTarget(run)} 场景${run.custom_instruction ? "，注入自定义指令" : ""}`,
      meta: toolCount ? `${toolCount} 个工具` : null,
      detail: {
        kv: [
          ...(run.custom_instruction ? [["指令来源", "用户自定义（--instruction）"]] : []),
          ...stageKV,
        ],
        thumbs: stages.find((s) => s.frame)?.frame?.cameras
          ? Object.values(stages.find((s) => s.frame).frame.cameras).slice(0, 3)
          : null,
        actions: uniqueFiles.slice(0, 4).map((f) => ({ label: f, onClick: () => openFileModal(run, f) })),
      },
    });

    // Flatten round items into raw semantic records, then group consecutive observe/act calls.
    const rawEntries = [];
    for (const r of rounds) {
      const textParts = (r.output || [])
        .filter((o) => o.type === "message" && o.text && o.text.trim())
        .map((o) => o.text.trim());
      const reasoningParts = (r.output || [])
        .filter((o) => o.type === "reasoning" && o.text && o.text.trim())
        .map((o) => o.text.trim());

      if (textParts.length && !r.calls.length) {
        rawEntries.push({
          rawKind: "note",
          id: `a-note-${r.index}`,
          timeAt: r.finished_at || r.started_at,
          text: textParts.join("\n"),
          roundIndex: r.index,
          isLast: r.index === rounds.length - 1,
        });
      } else if (reasoningParts.length && r.calls.length) {
        rawEntries.push({
          rawKind: "note",
          id: `a-rsn-${r.index}`,
          timeAt: r.started_at,
          text: reasoningParts[0],
          roundIndex: r.index,
          isLast: false,
        });
      }

      if (r.error && !r.calls.length) {
        rawEntries.push({
          rawKind: "standalone",
          item: {
            id: `a-err-${r.index}`,
            kind: "step",
            work: false,
            icon: "bolt",
            gutterTone: "red",
            timeAt: r.finished_at || r.started_at,
            lead: `第 ${r.index + 1} 轮模型请求出错`,
            meta: secsShort(r.duration_s),
            badge: { text: "异常", tone: "red" },
            note: String(r.error).slice(0, 110),
            detail: {
              actions: [{ label: `查看第 ${r.index + 1} 轮完整记录`, onClick: () => openRoundModal(run, trace, r.index) }],
            },
          },
        });
      }

      for (const cid of r.calls || []) {
        const c = callsById.get(cid);
        if (!c) continue;
        const callTime = c.finished_at || c.started_at || c.issued_at || r.finished_at;
        const thumbs = nearestAgentImages(trace, callTime).slice(0, 3);
        const isScript = c.name === "run_program" || c.executor === "script"
          || (c.nested && c.nested.length > 0) || c.arguments?.script != null || c.arguments?.code != null;

        if (c.name === "finish") {
          const reason = c.arguments?.summary || c.arguments?.reason || c.arguments?.message || "";
          const status = c.arguments?.status || (c.arguments?.success === false ? "failed" : "success");
          rawEntries.push({
            rawKind: "standalone",
            item: {
              id: `a-finish-${cid}`,
              kind: "post",
              work: false,
              icon: "flag",
              gutterTone: status === "success" ? "green" : "amber",
              timeAt: callTime,
              dest: "执行结论",
              preview: `finish(${status})${reason ? `: ${reason}` : ""}`,
              detail: {
                actions: [{ label: `查看第 ${r.index + 1} 轮完整记录`, onClick: () => openRoundModal(run, trace, r.index) }],
              },
            },
          });
          continue;
        }

        if (isScript) {
          const code = c.arguments?.script || c.arguments?.code || (typeof c.arguments === "string" ? c.arguments : JSON.stringify(c.arguments, null, 2));
          const nested = c.nested || [];
          const facts = [];
          if (nested.length) facts.push({ k: "子调用", v: nested.map((n) => n.name).join(" → ") });
          if (c.duration_s != null) facts.push({ k: "耗时", v: secsShort(c.duration_s) });
          if (c.success === false) facts.push({ k: "状态", v: "脚本执行失败", tone: "err" });
          const attempts = nested.map((n, ni) => ({
            tone: n.success === false ? "err" : "ok",
            text: `${ni + 1}. ${n.name}${n.robot?.steps_executed != null ? ` (${n.robot.steps_executed} 步)` : ""}`,
            dur: secsShort(n.duration_s),
          }));
          const lastNestedStep = [...nested].reverse().find((n) => n.robot?.native_steps != null)?.robot?.native_steps ?? null;
          rawEntries.push({
            rawKind: "standalone",
            item: {
              id: `a-call-${cid}`,
              kind: "step",
              work: false,
              icon: "code",
              gutterTone: c.success === false ? "red" : "accent",
              timeAt: callTime,
              stepNum: c.robot?.native_steps ?? lastNestedStep,
              lead: c.name,
              tail: nested.length ? ` · 运行控制脚本 · 含 ${nested.length} 次机器人调用` : " · 运行控制脚本",
              meta: secsShort(c.duration_s),
              badge: c.success === false ? { text: "失败", tone: "red" } : null,
              detail: {
                facts: facts.length ? facts : null,
                code: String(code || "").trim() || null,
                attempts: attempts.length ? attempts : null,
                thumbs: thumbs.length ? thumbs : null,
                actions: [{ label: `查看第 ${r.index + 1} 轮完整记录`, onClick: () => openRoundModal(run, trace, r.index) }],
              },
            },
          });
          continue;
        }

        const groupBucket = OBSERVE_TOOLS.has(c.name) ? "observe" : ACT_TOOLS.has(c.name) ? "act" : null;
        const facts = buildRobotFacts(c.robot);
        const kv = buildRobotKV(c);
        const stepObj = {
          id: `a-call-${cid}`,
          icon: groupBucket === "observe" ? "eye" : groupBucket === "act" ? "wrench" : "bolt",
          gutterTone: c.success === false ? "red" : "",
          timeAt: callTime,
          stepNum: c.robot?.native_steps ?? null,
          name: toolSummaryLine(c),
          dur: secsShort(c.duration_s),
          durationSec: c.duration_s || 0,
          failed: c.success === false,
          detail: {
            facts: facts.length ? facts : null,
            kv: kv.length ? kv : null,
            thumbs: thumbs.length ? thumbs : null,
            actions: [{ label: `第 ${r.index + 1} 轮完整记录`, onClick: () => openRoundModal(run, trace, r.index) }],
          },
        };

        if (groupBucket) {
          rawEntries.push({ rawKind: "groupable", bucket: groupBucket, step: stepObj });
        } else {
          rawEntries.push({
            rawKind: "standalone",
            item: {
              id: stepObj.id,
              kind: "step",
              work: false,
              icon: stepObj.icon,
              gutterTone: stepObj.gutterTone,
              timeAt: stepObj.timeAt,
              stepNum: stepObj.stepNum,
              summary: stepObj.name,
              meta: stepObj.dur,
              badge: stepObj.failed ? { text: "失败", tone: "red" } : null,
              detail: stepObj.detail,
            },
          });
        }
      }
    }

    // Coalesce consecutive groupable entries of the same bucket
    let idx = 0;
    let groupCounter = 0;
    while (idx < rawEntries.length) {
      const cur = rawEntries[idx];
      if (cur.rawKind === "note") {
        items.push({
          id: cur.id,
          kind: "note",
          work: !cur.isLast,
          icon: "note",
          timeAt: cur.timeAt,
          text: cur.text,
        });
        idx++;
        continue;
      }
      if (cur.rawKind === "standalone") {
        items.push(cur.item);
        idx++;
        continue;
      }
      // Collect run of same bucket
      const bucket = cur.bucket;
      const runSteps = [cur.step];
      let j = idx + 1;
      while (j < rawEntries.length && rawEntries[j].rawKind === "groupable" && rawEntries[j].bucket === bucket) {
        runSteps.push(rawEntries[j].step);
        j++;
      }
      if (runSteps.length === 1) {
        const s = runSteps[0];
        items.push({
          id: s.id,
          kind: "step",
          work: bucket === "observe" && !s.failed,
          icon: s.icon,
          gutterTone: s.gutterTone,
          timeAt: s.timeAt,
          stepNum: s.stepNum,
          summary: s.name,
          meta: s.dur,
          badge: s.failed ? { text: "失败", tone: "red" } : null,
          detail: s.detail,
        });
      } else {
        groupCounter++;
        const totalDur = runSteps.reduce((acc, s) => acc + (s.durationSec || 0), 0);
        const anyFailed = runSteps.some((s) => s.failed);
        const lastStepNum = [...runSteps].reverse().find((s) => s.stepNum != null)?.stepNum ?? null;
        items.push({
          id: `a-grp-${bucket}-${groupCounter}`,
          kind: "group",
          work: bucket === "observe" && !anyFailed,
          icon: bucket === "observe" ? "eye" : "wrench",
          gutterTone: anyFailed ? "red" : "",
          timeAt: runSteps[runSteps.length - 1].timeAt,
          stepNum: lastStepNum,
          summary: bucket === "observe"
            ? `观察场景与定位 · 共 ${runSteps.length} 项`
            : `执行机械臂动作 · 共 ${runSteps.length} 次`,
          meta: totalDur > 0 ? secsShort(totalDur) : null,
          badge: anyFailed ? { text: "含失败项", tone: "red" } : null,
          children: runSteps,
        });
      }
      idx = j;
    }

    // VLM visual verifier card (when completed or failed)
    const v = trace.ending?.verification;
    if (v && ((v.status === "completed" && v.backend === "vlm") || v.status === "failed")) {
      items.push({
        id: "a-verdict",
        kind: "verdict",
        work: false,
        icon: "shield",
        gutterTone: v.result === "success" ? "green" : v.status === "failed" ? "red" : "amber",
        timeAt: trace.t_end,
        stepNum: trace.ending?.steps ?? null,
        verification: v,
      });
    }

    // Final ending card (if not already emitted via finish, or when errors/verdicts exist)
    const hasFinishPost = items.some((it) => it.kind === "post");
    if (trace.ending && !hasFinishPost) {
      items.push({
        id: "a-end-card",
        kind: "post",
        work: false,
        icon: "flag",
        gutterTone: run.status === "success" ? "green" : run.status === "error" ? "red" : "amber",
        timeAt: trace.t_end,
        stepNum: trace.ending?.steps ?? null,
        dest: "结束判定",
        preview: (trace.ending.chain || []).join("\n") || trace.ending.agent_message || "运行已结束。",
      });
    }

    if (trace.ending) {
      const tok = run.usage?.total_tokens;
      items.push({
        id: "a-done",
        kind: "status",
        work: false,
        icon: run.status === "error" || run.status === "failure" ? "clock" : "check",
        gutterTone: run.status === "success" ? "green" : run.status === "error" || run.status === "failure" ? "red" : "amber",
        timeAt: trace.t_end,
        summary: `${RUN_STATUS[run.status] || "已结束"} · 总耗时 ${fmtDuration(run.elapsed_s)} · ${rounds.length} 轮模型${tok ? ` · ${fmtTokens(tok)} tokens` : ""}`,
      });
    } else if (trace.live) {
      items.push({
        id: "a-live",
        kind: "status",
        work: false,
        icon: "clock",
        gutterTone: "accent",
        summary: `运行中 · 已完成 ${rounds.length} 轮模型调用`,
      });
    }
    return items;
  }

  // ── Render semantic drawer ───────────────────────────────────────────────
  function renderToolDrawer(run, detail) {
    const box = el("div", { class: "tool-drawer" });
    if (detail.facts?.length) {
      box.append(el("div", { class: "tp-facts" },
        ...detail.facts.map((f) => el("span", { class: `tp-fact ${f.tone || ""}` }, el("b", { text: f.k }), f.v)),
      ));
    }
    if (detail.kv?.length) {
      const kvGrid = el("div", { class: "tp-kv" });
      for (const [k, v] of detail.kv) {
        kvGrid.append(el("span", { class: "tp-kv-k", text: k }), el("span", { class: "tp-kv-v", text: String(v) }));
      }
      box.append(kvGrid);
    }
    if (detail.attempts?.length) {
      box.append(el("div", { class: "tp-attempts" },
        ...detail.attempts.map((a) => el("div", { class: `tp-attempt ${a.tone || ""}` },
          el("span", { text: a.text }),
          el("span", { style: "font-family:var(--font-mono);font-size:11px;flex-shrink:0;", text: a.dur || "" }),
        )),
      ));
    }
    if (detail.code) {
      box.append(el("pre", { class: "tp-code", text: detail.code }));
    }
    if (detail.table) {
      const tbl = el("table", { class: "tp-table" },
        el("thead", {}, el("tr", {}, ...detail.table.headers.map((hd) => el("th", { text: hd })))),
        el("tbody", {}, ...detail.table.rows.map((r) => el("tr", { class: r.clamped ? "clamped" : "" },
          el("td", { text: `#${r.step}${r.clamped ? " · 限幅" : ""}` }),
          el("td", { text: r.x }),
          el("td", { text: r.y }),
          el("td", { text: r.z }),
          el("td", { text: r.g }),
          el("td", { text: r.err }),
        ))),
      );
      box.append(el("div", { class: "tp-table-wrap" }, tbl));
    }
    if (detail.thumbs?.length) {
      box.append(el("div", { class: "tp-thumbs" },
        ...detail.thumbs.map((path, i) => {
          const thumbUrl = traceFileUrl(run.id, path, 320);
          const fullUrl = traceFileUrl(run.id, path);
          return el("img", {
            src: thumbUrl,
            alt: `步骤参考帧 ${i + 1}`,
            loading: "lazy",
            onclick: (e) => { e.stopPropagation(); openLightbox(fullUrl, `步骤参考帧 ${i + 1}`); },
          });
        }),
      ));
    }
    if (detail.actions?.length) {
      box.append(el("div", { class: "tp-actions" },
        ...detail.actions.map((act) => el("button", {
          class: "tp-action-btn",
          type: "button",
          onclick: (e) => { e.stopPropagation(); act.onClick(); },
          text: act.label,
        })),
      ));
    }
    return box;
  }

  function renderTimeline(container, run, trace, uiState, onSelectItem) {
    const items = trace.kind === "direct"
      ? projectDirectTimeline(run, trace)
      : projectAgentTimeline(run, trace);
    const visible = uiState.filterKey ? items.filter((it) => !it.work) : items;
    const tl = el("div", { class: "timeline" });
    tl.append(el("div", { class: "tl-hint", text: "执行记录 · 点击任意步骤可展开细节并同步左侧大视窗" }));

    if (!visible.length) {
      tl.append(el("div", { class: "s-muted", style: "text-align:center;padding:24px 0;", text: "暂无步骤记录" }));
      put(container, tl);
      return;
    }

    visible.forEach((it, idx) => {
      if (it.timeSep) tl.append(el("div", { class: "tl-time-sep", text: it.timeSep }));
      const isLast = idx === visible.length - 1;
      const isOpen = uiState.expanded.has(it.id);
      const isSel = uiState.selectedStepId === it.id;

      const row = el("div", {
        class: `tl-item${isLast ? " tl-last" : ""}${isSel ? " is-selected" : ""}${it.gutterTone === "red" ? " is-failed" : ""}`,
        "data-step-id": it.id,
      });
      row.append(el("div", { class: `tl-gutter ${it.gutterTone || ""}` }, ico(it.icon || "bolt")));
      const main = el("div", { class: "tl-main" });

      if (it.kind === "verdict") {
        const vBox = window.StageUI?.buildVerificationBox?.(it.verification, run);
        if (vBox) main.append(vBox);
      } else if (it.kind === "post") {
        const lines = String(it.preview || "").split("\n");
        const long = lines.length > 3 || String(it.preview || "").length > 160;
        const folded = long && !isOpen;
        main.append(
          el("div", { class: "tl-post-head" },
            el("span", { class: "tl-post-dest", text: it.dest || "摘要" }),
            long ? el("button", {
              class: "tl-right",
              type: "button",
              "aria-expanded": String(isOpen),
              onclick: () => {
                if (isOpen) uiState.expanded.delete(it.id); else uiState.expanded.add(it.id);
                onSelectItem(it, false);
              },
            }, el("span", { text: isOpen ? "收起" : "展开" }), el("span", { class: `chev${isOpen ? " open" : ""}` }, ico("chevDown"))) : null,
          ),
          el("div", {
            class: `tl-post-card${folded ? " folded" : ""}`,
            onclick: () => {
              if (long) { if (isOpen) uiState.expanded.delete(it.id); else uiState.expanded.add(it.id); }
              onSelectItem(it, true);
            },
            text: it.preview,
          }),
        );
        if (it.detail?.actions?.length) {
          main.append(el("div", { class: "tp-actions", style: "margin-top:6px;" },
            ...it.detail.actions.map((act) => el("button", {
              class: "tp-action-btn", type: "button",
              onclick: (e) => { e.stopPropagation(); act.onClick(); },
              text: act.label,
            })),
          ));
        }
      } else if (it.kind === "note") {
        const raw = String(it.text || "").trim();
        const firstLine = raw.split("\n")[0];
        const longNote = raw.length > 120 || raw.includes("\n");
        const preview = firstLine.length > 110 ? `${firstLine.slice(0, 109)}…` : firstLine;
        if (!longNote) {
          main.append(el("div", {
            class: "tl-summary muted",
            style: "cursor:pointer;",
            onclick: () => onSelectItem(it, true),
            text: raw,
          }));
        } else {
          main.append(el("button", {
            class: "tl-row-btn",
            type: "button",
            "aria-expanded": String(isOpen),
            onclick: () => {
              if (isOpen) uiState.expanded.delete(it.id); else uiState.expanded.add(it.id);
              onSelectItem(it, true);
            },
          },
            el("div", { class: "tl-summary-wrap" }, el("div", { class: "tl-summary muted", text: preview })),
            el("span", { class: "tl-right" }, el("span", { class: `chev${isOpen ? " open" : ""}` }, ico("chevDown"))),
          ));
          if (isOpen) main.append(el("div", { class: "tl-note-card", text: raw }));
        }
      } else if (it.kind === "status") {
        main.append(el("div", {
          class: "tl-summary",
          style: "font-weight:500;cursor:pointer;",
          onclick: () => onSelectItem(it, true),
          text: it.summary,
        }));
      } else {
        const expandable = Boolean(it.detail || (it.children && it.children.length));
        const sumEl = el("div", { class: "tl-summary" });
        if (it.lead) {
          sumEl.append(el("span", { class: "tl-lead", text: it.lead }));
          if (it.tail) sumEl.append(document.createTextNode(it.tail));
        } else {
          sumEl.append(document.createTextNode(it.summary || ""));
        }
        if (it.meta) sumEl.append(el("span", { class: "tl-meta", text: ` · ${it.meta}` }));

        const summaryWrap = el("div", { class: "tl-summary-wrap" }, sumEl);
        if (it.note) summaryWrap.append(el("div", { class: "tl-note-line", text: it.note }));

        const right = el("span", { class: "tl-right" });
        if (it.stepNum != null && it.id !== "d-start" && it.id !== "a-start") {
          right.append(el("span", { class: "tl-step-chip", text: `步 ${it.stepNum}` }));
        }
        if (it.badge) right.append(el("span", { class: `tl-badge ${it.badge.tone || ""}`, text: it.badge.text }));
        if (expandable) right.append(el("span", { class: `chev${isOpen ? " open" : ""}` }, ico("chevDown")));

        main.append(el("button", {
          class: "tl-row-btn",
          type: "button",
          onclick: () => {
            if (expandable) {
              if (isOpen) uiState.expanded.delete(it.id); else uiState.expanded.add(it.id);
            }
            onSelectItem(it, true);
          },
        }, summaryWrap, right));

        if (isOpen && it.detail) main.append(renderToolDrawer(run, it.detail));
        if (isOpen && it.children?.length) {
          const kids = el("div", { class: "tl-children" });
          for (const ch of it.children) {
            const cOpen = uiState.expanded.has(ch.id);
            const cSel = uiState.selectedStepId === ch.id;
            const sub = el("div", { class: "tl-substep" });
            sub.append(el("button", {
              class: `tl-sub-head${cSel ? " selected" : ""}`,
              type: "button",
              onclick: () => {
                if (cOpen) uiState.expanded.delete(ch.id); else uiState.expanded.add(ch.id);
                onSelectItem(ch, true);
              },
            },
              el("span", { class: "tl-sub-left" }, ico(ch.icon || "wrench"), el("span", { class: "tl-sub-name", text: ch.name })),
              el("span", { class: "tl-right" },
                ch.failed ? el("span", { class: "tl-badge red", text: "失败" }) : null,
                ch.dur ? el("span", { class: "tl-sub-dur", text: ch.dur }) : null,
                el("span", { class: `chev${cOpen ? " open" : ""}` }, ico("chevDown")),
              ),
            ));
            if (cOpen && ch.detail) sub.append(renderToolDrawer(run, ch.detail));
            kids.append(sub);
          }
          main.append(kids);
        }
      }

      row.append(main);
      tl.append(row);
    });

    put(container, tl);
  }

  // ── Deep Inspection Modals (Lossless round / inference view) ─────────────
  async function openInferenceModal(run, trace, idx) {
    const call = trace.calls[idx];
    openModal({
      title: `推理 #${call.index} · 控制步 ${call.start_step}→${call.end_step}`,
      render: async (body, tabs) => {
        put(body, el("div", { class: "s-muted", text: "正在读取完整推理记录…" }));
        let d;
        try {
          d = await api(`/api/trace/${encodeURIComponent(run.id)}/rounds/${idx}`);
        } catch (err) {
          put(body, el("div", { class: "notice error", text: err.message }));
          return;
        }
        const renderPart = (p) => p.type === "image"
          ? el("img", {
              src: traceFileUrl(run.id, p.path, 320),
              style: "width:140px;height:105px;object-fit:cover;border-radius:8px;border:1px solid var(--line);cursor:zoom-in;",
              onclick: () => openLightbox(traceFileUrl(run.id, p.path), p.path),
            })
          : el("pre", { class: "modal-pre", text: p.text ?? JSON.stringify(p, null, 2) });

        const views = {
          attempts: ["尝试与耗时", () => (d.attempts || []).map((a) => el("div", { class: `modal-item${a.error ? " bad" : ""}` },
            el("div", { class: "modal-item-head" },
              el("strong", { text: `第 ${a.attempt} 次尝试` }),
              el("span", { class: "s-muted", text: `${secsShort(a.latency_s)} · ${shortAttemptReason(a)} · ${fmtTokens(a.usage?.total_tokens)} tokens` }),
            ),
            a.error ? el("div", { style: "color:var(--red);font-size:12.5px;", text: String(a.error) }) : null,
            a.reasoning ? el("details", {}, el("summary", { class: "s-muted", text: `思考过程（${fmtInt(a.reasoning.length)} 字）` }), el("pre", { class: "modal-pre", text: a.reasoning })) : null,
            a.content && a.finish_reason !== "error" ? el("pre", { class: "modal-pre", text: a.content }) : null,
            a.tool_calls?.length ? el("pre", { class: "modal-pre", text: JSON.stringify(a.tool_calls, null, 2) }) : null,
          ))],
          input: ["模型输入", () => (d.messages || []).map((m) => el("div", { class: "modal-item" },
            el("div", { class: "modal-item-head" }, el("strong", { text: m.role || "message" })),
            typeof m.content === "string"
              ? el("pre", { class: "modal-pre", text: m.content })
              : el("div", { style: "display:flex;flex-direction:column;gap:8px;" }, ...(m.content || []).map(renderPart)),
          ))],
          output: ["原始参数与执行", () => [
            el("div", { class: "s-muted", text: "模型输出的原始参数：" }),
            el("pre", { class: "modal-pre", text: JSON.stringify(d.arguments, null, 2) }),
            el("div", { class: "s-muted", text: "每步目标与实测状态：" }),
            el("pre", { class: "modal-pre", text: JSON.stringify((d.executed || []).map((e) => ({ row: e.row + 1, step: e.step, target: d.targets?.[e.row], measured: e.measured })), null, 2) }),
          ]],
          tools: ["工具定义", () => [el("pre", { class: "modal-pre", text: JSON.stringify({ model: d.model, tool_choice: d.tool_choice, tools: d.tools }, null, 2) })]],
        };

        const showTab = (key) => {
          put(tabs, ...Object.entries(views).map(([k, [label]]) => el("button", {
            class: `modal-tab${k === key ? " active" : ""}`, type: "button", onclick: () => showTab(k), text: label,
          })));
          const content = views[key][1]();
          put(body, ...(Array.isArray(content) ? content : [content]));
          body.scrollTop = 0;
        };
        showTab("attempts");
      },
    });
  }

  async function openRoundModal(run, trace, index) {
    openModal({
      title: `第 ${index + 1} 轮 · 完整模型记录`,
      render: async (body, tabs) => {
        put(body, el("div", { class: "s-muted", text: "正在读取本轮记录…" }));
        let d;
        try {
          d = await api(`/api/trace/${encodeURIComponent(run.id)}/rounds/${index}`);
        } catch (err) {
          put(body, el("div", { class: "notice error", text: err.message }));
          return;
        }
        const renderItem = (item) => el("div", { class: "modal-item" },
          el("div", { class: "modal-item-head" },
            el("strong", { text: item.name ? `${item.type} · ${item.name}` : `${item.role || item.type}` }),
            el("span", { class: "s-muted", text: `${fmtInt(item.chars)} 字${item.images?.length ? ` · ${item.images.length} 图` : ""}` }),
          ),
          item.text ? el("pre", { class: "modal-pre", text: item.text }) : null,
          item.images?.length ? el("div", { class: "tp-thumbs" }, ...item.images.map((p) => el("img", {
            src: traceFileUrl(run.id, p, 320), onclick: () => openLightbox(traceFileUrl(run.id, p), p),
          }))) : null,
        );

        const views = {
          input: ["输入消息", () => [
            d.instructions ? el("details", {}, el("summary", { class: "s-muted", text: `系统指令（${fmtInt(d.instructions.length)} 字）` }), el("pre", { class: "modal-pre", text: d.instructions })) : null,
            ...(d.input || []).map(renderItem),
          ]],
          output: ["模型输出", () => (d.output || []).map(renderItem)],
          tools: ["可用工具", () => [el("pre", { class: "modal-pre", text: JSON.stringify(d.tools || [], null, 2) })]],
          meta: ["原始元数据", () => [el("pre", { class: "modal-pre", text: JSON.stringify(d.meta || {}, null, 2) })]],
        };

        const showTab = (key) => {
          put(tabs, ...Object.entries(views).map(([k, [label]]) => el("button", {
            class: `modal-tab${k === key ? " active" : ""}`, type: "button", onclick: () => showTab(k), text: label,
          })));
          const content = views[key][1]();
          put(body, ...(Array.isArray(content) ? content : [content]));
          body.scrollTop = 0;
        };
        showTab("input");
      },
    });
  }

  window.Steps = {
    renderTimeline,
    openInferenceModal,
    openRoundModal,
    nearestDirectImages,
    nearestAgentImages,
  };
})();
