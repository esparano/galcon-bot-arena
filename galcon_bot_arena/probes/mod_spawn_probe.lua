-- mod_spawn_probe.lua
-- Dedicated Galcon 2 mod to measure EXACT ship spawn coordinates, spawn radius/shape,
-- and frame-by-frame (60 Hz) settling behavior from frame 0 (instant of fleet_send)
-- through frame 30 (~0.5s).
--
-- Experiments:
--   A. Single-ship spawn scatter (100 launches each):
--      - r=12 (prod=15), target at 0 deg (+x)
--      - r=24 (prod=100), target at 0 deg (+x)
--      - r=24 (prod=100), target at 45 deg (+x, +y)
--      Logs (x, y) at frame 0 (immediately after fleet_send returns, BEFORE any physics)
--      and frames 1, 2, 3, 5, 10.
--   B. Multi-ship launch & 60 Hz settling (15 launches each):
--      - ships in {5, 20, 60, 100} x src_r in {12, 24}
--      Logs (x, y, r, ships) at frame 0 and EVERY 60 Hz frame 1..30.
--   C. Also probes whether g2.search("ship") exposes individual ship items.
--
-- Output is written to g2.data and chunked to cuzcode.log (G2_SPAWN_PROBE_BEGIN..END)
-- with flush padding so Python can read it immediately.

local FAST_TICKS = 10

local function round4(v)
    if v == nil then return 0 end
    return math.floor(v * 10000 + 0.5) / 10000
end

local SINGLE_SPECS = {
    { name = "single_r12_0deg",  prod = 15,  dx = 260, dy = 0,   trials = 100 },
    { name = "single_r24_0deg",  prod = 100, dx = 260, dy = 0,   trials = 100 },
    { name = "single_r24_45deg", prod = 100, dx = 180, dy = 180, trials = 100 },
}

local MULTI_SPECS = {
    { name = "multi_5_r12",   prod = 15,  ships = 5,   trials = 15 },
    { name = "multi_20_r12",  prod = 15,  ships = 20,  trials = 15 },
    { name = "multi_60_r12",  prod = 15,  ships = 60,  trials = 15 },
    { name = "multi_100_r12", prod = 15,  ships = 100, trials = 15 },
    { name = "multi_5_r24",   prod = 100, ships = 5,   trials = 15 },
    { name = "multi_20_r24",  prod = 100, ships = 20,  trials = 15 },
    { name = "multi_60_r24",  prod = 100, ships = 60,  trials = 15 },
    { name = "multi_100_r24", prod = 100, ships = 100, trials = 15 },
}

local S = nil

local function buildJobs()
    local jobs = {}
    for _, sp in ipairs(SINGLE_SPECS) do
        jobs[#jobs + 1] = {
            kind = "single",
            name = sp.name,
            prod = sp.prod,
            dx = sp.dx,
            dy = sp.dy,
            trials = sp.trials,
            max_frames = 10,
            keep_frames = { [0] = true, [1] = true, [2] = true, [3] = true, [5] = true, [10] = true },
        }
    end
    for _, sp in ipairs(MULTI_SPECS) do
        jobs[#jobs + 1] = {
            kind = "multi",
            name = sp.name,
            prod = sp.prod,
            ships = sp.ships,
            dx = 280,
            dy = 0,
            trials = sp.trials,
            max_frames = 30,
            keep_frames = nil, -- keep every single frame 0..30
        }
    end
    return jobs
end

local function probeShipSearchOnce()
    if S.ship_search_checked then return end
    S.ship_search_checked = true
    local ok, res = pcall(function() return g2.search("ship") end)
    if ok and res and #res > 0 then
        local sample = {}
        for i = 1, math.min(5, #res) do
            local o = res[i]
            sample[i] = {
                n = o.n,
                x = round4(o.position_x),
                y = round4(o.position_y),
                r = round4(o.ship_r),
            }
        end
        S.ship_search_info = { ok = true, count = #res, sample = sample }
    else
        S.ship_search_info = { ok = ok, count = (ok and res) and #res or 0 }
    end
end

local function setupTrial(job, trial_idx)
    g2.game_reset()
    g2.view_set(0, 0, 480, 320)

    local u0 = g2.new_user("neutral", 0x666666)
    u0.user_neutral = true
    u0.ships_production_enabled = 0

    local u1 = g2.new_user("P1", 0xff4444)
    u1.ships_production_enabled = 0 -- freeze production so ship counts are exact!
    local viewer = g2.new_user("viewer", 0xffffff)
    g2.player = viewer

    local sx, sy = 100, 120
    local tx, ty = sx + job.dx, sy + job.dy
    local init_ships = (job.kind == "single") and 20 or job.ships
    local pct = (job.kind == "single") and 5 or 100

    local src = g2.new_planet(u1, sx, sy, job.prod, init_ships)
    local dst = g2.new_planet(u0, tx, ty, 50, 1000)

    S.src_x = round4(src.position_x)
    S.src_y = round4(src.position_y)
    S.src_r = round4(src.planet_r)
    S.dst_x = round4(dst.position_x)
    S.dst_y = round4(dst.position_y)
    S.dst_r = round4(dst.planet_r)

    -- Launch fleet IMMEDIATELY and record frame 0 BEFORE any loop(t) physics runs!
    local fl = src:fleet_send(pct, dst)
    S.fleet = fl
    S.frame = 0
    S.t = 0.0
    S.cur_frames = {}

    if job.kind == "multi" then
        probeShipSearchOnce()
    end

    S.cur_frames[#S.cur_frames + 1] = {
        f = 0,
        t = 0.0,
        x = fl and round4(fl.position_x) or nil,
        y = fl and round4(fl.position_y) or nil,
        r = fl and round4(fl.fleet_r) or nil,
        ships = fl and round4(fl.fleet_ships) or nil,
    }

    g2.new_label("Spawn Probe: " .. job.name .. " (" .. trial_idx .. "/" .. job.trials .. ")", 240, 16, 0xffffff)
    g2.state = "play"
    g2.speed = 1
    g2.ticks = FAST_TICKS
end

local function finishAll()
    S.finished = true
    g2.speed = 1
    g2.ticks = 1

    local payload = {
        format_version = 1,
        source = "galcon2_mod_spawn_probe",
        ship_search_info = S.ship_search_info,
        jobs = S.results,
    }
    local encoded = json.encode(payload)
    g2.data = encoded

    local chunk_size = 750
    local total_chunks = math.ceil(#encoded / chunk_size)
    print("G2_SPAWN_PROBE_BEGIN:" .. total_chunks)
    for i = 1, total_chunks do
        local a = (i - 1) * chunk_size + 1
        local b = math.min(#encoded, i * chunk_size)
        print("G2_SPAWN_PROBE_CHUNK:" .. i .. ":" .. string.sub(encoded, a, b))
    end
    print("G2_SPAWN_PROBE_END:" .. #encoded)
    local pad = string.rep(".", 250)
    for i = 1, 20 do
        print("G2_SPAWN_PROBE_FLUSH:" .. i .. ":" .. pad)
    end

    g2.html = [[
        <table>
            <tr><td><h1>Spawn Probe Complete!</h1></td></tr>
            <tr><td><p>Captured exact frame-0 spawn clouds &amp; 60 Hz settle curves.</p></td></tr>
            <tr><td><p>JSON size: ]] .. #encoded .. [[ bytes (saved to cuzcode.log).</p></td></tr>
            <tr><td><input type='button' value='Re-run' onclick='rerun' /></td></tr>
            <tr><td><input type='button' value='Quit' onclick='quit' /></td></tr>
        </table>
    ]]
    g2.state = "pause"
end

local function startNextTrial()
    local job = S.jobs[S.job_idx]
    if S.trial_idx > job.trials then
        S.results[#S.results + 1] = {
            name = job.name,
            kind = job.kind,
            prod = job.prod,
            ships = (job.kind == "single") and 1 or job.ships,
            src = { x = S.src_x, y = S.src_y, r = S.src_r },
            dst = { x = S.dst_x, y = S.dst_y, r = S.dst_r },
            trials = S.cur_job_trials,
        }
        S.job_idx = S.job_idx + 1
        if S.job_idx > #S.jobs then
            finishAll()
            return
        end
        S.trial_idx = 1
        S.cur_job_trials = {}
        job = S.jobs[S.job_idx]
    end
    setupTrial(job, S.trial_idx)
end

function init()
    S = {
        jobs = buildJobs(),
        job_idx = 1,
        trial_idx = 1,
        cur_job_trials = {},
        results = {},
        finished = false,
        ship_search_checked = false,
        ship_search_info = nil,
    }
    startNextTrial()
end

function loop(t)
    if not S or S.finished then return end
    local job = S.jobs[S.job_idx]
    S.frame = S.frame + 1
    S.t = S.t + t

    local fl = S.fleet
    local keep = (job.keep_frames == nil) or job.keep_frames[S.frame]
    if keep then
        -- Re-fetch via g2.search("fleet") in case fleet handle needs fresh lookup
        local fleets = g2.search("fleet")
        local f = fleets[1]
        S.cur_frames[#S.cur_frames + 1] = {
            f = S.frame,
            t = round4(S.t),
            x = f and round4(f.position_x) or nil,
            y = f and round4(f.position_y) or nil,
            r = f and round4(f.fleet_r) or nil,
            ships = f and round4(f.fleet_ships) or nil,
        }
    end

    if S.frame >= job.max_frames then
        S.cur_job_trials[#S.cur_job_trials + 1] = S.cur_frames
        S.trial_idx = S.trial_idx + 1
        startNextTrial()
    end
end

function event(e)
    if e.type == "onclick" then
        if e.value == "rerun" then
            init()
        elseif e.value == "quit" then
            g2.state = "quit"
        end
    elseif e.type == "pause" then
        g2.state = "pause"
    end
end
