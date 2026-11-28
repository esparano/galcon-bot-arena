-- mod_physics_probe.lua
-- Self-contained Galcon 2 mod that runs 10 deterministic physics micro-scenarios
-- at native 60 Hz simulation fidelity (fast-forwarded via g2.ticks) and logs
-- exact planet/fleet trajectories for parity verification against sim_core.cpp.
--
-- Output is written to BOTH:
--   1. g2.data (JSON string persisted by Galcon 2)
--   2. print() chunks wrapped in G2_PROBE_BEGIN / G2_PROBE_CHUNK / G2_PROBE_END
--      (captured in %APPDATA%\Galcon 2\cuzcode.log and stdout)
--
-- Usage:
--   Drop this file into your Galcon 2 mods directory, run it in Galcon 2,
--   wait ~2-5 seconds until the screen says "ALL SCENARIOS COMPLETE",
--   then run: python -m probes.verify_physics --from-log

LICENSE = [[
MIT License - Galcon HiveMind Physics Probe
]]

--------------------------------------------------------------------------------
-- Scenario Definitions
--------------------------------------------------------------------------------
-- Planet spec: { tag, owner ("N"|"P1"|"P2"), x, y, prod, ships }
-- Order spec:
--   { t = seconds, kind = "send", from = tag, to = tag, percent = int, fleet_tag = optional_string }
--   { t = seconds, kind = "redir", fleet_tag = string, to = tag }
-- Note: All coordinates lie inside [0, 480] x [0, 320] with >= 12.5u clearance
-- so planets_settle() is NOT needed and coordinates remain exact.

local SAMPLE_DT = 0.05   -- 20 Hz sampling (matches sim_core.cpp 5 substeps per 0.25s tick)
local FAST_TICKS = 8     -- 8x real-time at native g2.speed = 1 (60 Hz G2 physics)

local SCENARIOS = {
    {
        name = "free_flight_1",
        description = "Single ship free-space flight over 200u",
        duration = 6.0,
        planets = {
            { tag = "src", owner = "P1", x = 100, y = 160, prod = 100, ships = 20 },
            { tag = "dst", owner = "N",  x = 300, y = 160, prod = 100, ships = 1000 },
        },
        orders = {
            { t = 0.05, kind = "send", from = "src", to = "dst", percent = 5 },
        },
    },
    {
        name = "free_flight_20",
        description = "20-ship flock free-space flight & gradual landing over 200u",
        duration = 6.5,
        planets = {
            { tag = "src", owner = "P1", x = 100, y = 160, prod = 100, ships = 20 },
            { tag = "dst", owner = "N",  x = 300, y = 160, prod = 100, ships = 1000 },
        },
        orders = {
            { t = 0.05, kind = "send", from = "src", to = "dst", percent = 100 },
        },
    },
    {
        name = "free_flight_100",
        description = "100-ship large flock flight & gradual landing over 240u",
        duration = 8.0,
        planets = {
            { tag = "src", owner = "P1", x = 80,  y = 160, prod = 100, ships = 100 },
            { tag = "dst", owner = "N",  x = 320, y = 160, prod = 100, ships = 1000 },
        },
        orders = {
            { t = 0.05, kind = "send", from = "src", to = "dst", percent = 100 },
        },
    },
    {
        name = "prod_and_rounding",
        description = "Production rates (15/50/100), planet radii, fractional ships & send rounding",
        duration = 4.0,
        planets = {
            { tag = "p15",  owner = "P1", x = 80,  y = 80,  prod = 15,  ships = 13 },
            { tag = "p50",  owner = "P1", x = 80,  y = 160, prod = 50,  ships = 7 },
            { tag = "p100", owner = "P1", x = 80,  y = 240, prod = 100, ships = 1 },
            { tag = "sink", owner = "N",  x = 380, y = 160, prod = 50,  ships = 500 },
        },
        orders = {
            { t = 0.25, kind = "send", from = "p15",  to = "sink", percent = 25 },
            { t = 0.50, kind = "send", from = "p50",  to = "sink", percent = 50 },
            { t = 0.75, kind = "send", from = "p100", to = "sink", percent = 5 },
            { t = 1.00, kind = "send", from = "p15",  to = "sink", percent = 50 },
        },
    },
    {
        name = "obstacle_center_20",
        description = "20 ships flying dead-center into a large blocking planet",
        duration = 11.5,
        planets = {
            { tag = "src",   owner = "P1", x = 80,  y = 160, prod = 50,  ships = 20 },
            { tag = "block", owner = "N",  x = 220, y = 160, prod = 100, ships = 500 },
            { tag = "dst",   owner = "N",  x = 360, y = 160, prod = 50,  ships = 1000 },
        },
        orders = {
            { t = 0.05, kind = "send", from = "src", to = "dst", percent = 100 },
        },
    },
    {
        name = "obstacle_offset_60",
        description = "60 ships grazing a 10u off-center large blocking planet",
        duration = 11.5,
        planets = {
            { tag = "src",   owner = "P1", x = 80,  y = 160, prod = 50,  ships = 60 },
            { tag = "block", owner = "N",  x = 220, y = 170, prod = 100, ships = 500 },
            { tag = "dst",   owner = "N",  x = 360, y = 160, prod = 50,  ships = 1000 },
        },
        orders = {
            { t = 0.05, kind = "send", from = "src", to = "dst", percent = 100 },
        },
    },
    {
        name = "bottleneck_gap_60",
        description = "60 ships squeezing through a 24u surface-to-surface 2-planet bottleneck",
        duration = 11.5,
        planets = {
            { tag = "src",    owner = "P1", x = 80,  y = 160, prod = 50,  ships = 60 },
            { tag = "top",    owner = "N",  x = 220, y = 124, prod = 100, ships = 500 },
            { tag = "bottom", owner = "N",  x = 220, y = 196, prod = 100, ships = 500 },
            { tag = "dst",    owner = "N",  x = 360, y = 160, prod = 50,  ships = 1000 },
        },
        orders = {
            { t = 0.05, kind = "send", from = "src", to = "dst", percent = 100 },
        },
    },
    {
        name = "multi_fleet_same_target",
        description = "Two staggered friendly fleets converging on the same target",
        duration = 9.0,
        planets = {
            { tag = "src1", owner = "P1", x = 80,  y = 100, prod = 50,  ships = 30 },
            { tag = "src2", owner = "P1", x = 80,  y = 220, prod = 50,  ships = 30 },
            { tag = "dst",  owner = "N",  x = 340, y = 160, prod = 100, ships = 1000 },
        },
        orders = {
            { t = 0.05, kind = "send", from = "src1", to = "dst", percent = 100 },
            { t = 0.30, kind = "send", from = "src2", to = "dst", percent = 100 },
        },
    },
    {
        name = "redirect_90_and_180",
        description = "Mid-flight 90-degree turn and 180-degree U-turn redirects (30 ships each)",
        duration = 9.5,
        planets = {
            { tag = "srcA", owner = "P1", x = 100, y = 160, prod = 50, ships = 30 },
            { tag = "dstA", owner = "N",  x = 360, y = 160, prod = 50, ships = 1000 },
            { tag = "turn", owner = "N",  x = 230, y = 40,  prod = 50, ships = 1000 },
            { tag = "srcB", owner = "P1", x = 100, y = 260, prod = 50, ships = 30 },
            { tag = "dstB", owner = "N",  x = 360, y = 260, prod = 50, ships = 1000 },
        },
        orders = {
            { t = 0.05, kind = "send",  from = "srcA", to = "dstA", percent = 100, fleet_tag = "fA" },
            { t = 0.05, kind = "send",  from = "srcB", to = "dstB", percent = 100, fleet_tag = "fB" },
            { t = 1.55, kind = "redir", fleet_tag = "fA", to = "turn" },
            { t = 2.05, kind = "redir", fleet_tag = "fB", to = "srcB" },
        },
    },
    {
        name = "contested_capture",
        description = "Simultaneous equal 3-way combat + 1-tick staggered contested neutral capture",
        duration = 6.0,
        planets = {
            { tag = "p1",   owner = "P1", x = 100, y = 160, prod = 50,  ships = 60 },
            { tag = "p2",   owner = "P2", x = 340, y = 160, prod = 50,  ships = 60 },
            { tag = "mid1", owner = "N",  x = 220, y = 160, prod = 100, ships = 15 },
            { tag = "mid2", owner = "N",  x = 220, y = 260, prod = 100, ships = 10 },
        },
        orders = {
            { t = 0.05, kind = "send", from = "p1", to = "mid1", percent = 35 },
            { t = 0.05, kind = "send", from = "p2", to = "mid1", percent = 35 },
            { t = 0.25, kind = "send", from = "p1", to = "mid2", percent = 50 },
            { t = 0.50, kind = "send", from = "p2", to = "mid2", percent = 50 },
        },
    },
    {
        name = "unit_count_below_17",
        description = "Verify 1:1 physical units for <=17 ships (5, 12, 16, 17) vs sqrt(17*n) above (18, 25)",
        duration = 8.0,
        planets = {
            { tag = "s5",   owner = "P1", x = 80,  y = 40,  prod = 0,  ships = 5 },
            { tag = "s12",  owner = "P1", x = 80,  y = 95,  prod = 0,  ships = 12 },
            { tag = "s16",  owner = "P1", x = 80,  y = 150, prod = 0,  ships = 16 },
            { tag = "s17",  owner = "P1", x = 80,  y = 205, prod = 0,  ships = 17 },
            { tag = "s18",  owner = "P1", x = 80,  y = 260, prod = 0,  ships = 18 },
            { tag = "s25",  owner = "P1", x = 150, y = 290, prod = 0,  ships = 25 },
            { tag = "sink", owner = "N",  x = 340, y = 160, prod = 50, ships = 1000 },
        },
        orders = {
            { t = 0.05, kind = "send", from = "s5",  to = "sink", percent = 100 },
            { t = 0.60, kind = "send", from = "s12", to = "sink", percent = 100 },
            { t = 1.20, kind = "send", from = "s16", to = "sink", percent = 100 },
            { t = 1.80, kind = "send", from = "s17", to = "sink", percent = 100 },
            { t = 2.40, kind = "send", from = "s18", to = "sink", percent = 100 },
            { t = 3.00, kind = "send", from = "s25", to = "sink", percent = 100 },
        },
    },
    {
        name = "send_rounding_edges",
        description = "Fractional ship send rounding edge cases (10.9@100%, 10.9@50%, 1.9@50%, 0.9@100%)",
        duration = 2.5,
        planets = {
            { tag = "a",    owner = "P1", x = 80,  y = 70,  prod = 100, ships = 10 },
            { tag = "b",    owner = "P1", x = 80,  y = 135, prod = 100, ships = 10 },
            { tag = "c",    owner = "P1", x = 80,  y = 200, prod = 100, ships = 1 },
            { tag = "d",    owner = "P1", x = 80,  y = 265, prod = 100, ships = 0 },
            { tag = "sink", owner = "N",  x = 380, y = 160, prod = 50,  ships = 500 },
        },
        orders = {
            -- At prod=100 (2 ships/sec), t=0.45s adds +0.90 ships -> 10.9, 10.9, 1.9, 0.9
            { t = 0.45, kind = "send", from = "a", to = "sink", percent = 100 },
            { t = 0.45, kind = "send", from = "b", to = "sink", percent = 50 },
            { t = 0.45, kind = "send", from = "c", to = "sink", percent = 50 },
            { t = 0.45, kind = "send", from = "d", to = "sink", percent = 100 },
        },
    },
    {
        name = "opposing_fleets_crossing",
        description = "40 P1 ships and 40 P2 ships crossing head-on along the same corridor",
        duration = 8.5,
        planets = {
            { tag = "p1", owner = "P1", x = 80,  y = 160, prod = 50, ships = 40 },
            { tag = "p2", owner = "P2", x = 360, y = 160, prod = 50, ships = 40 },
        },
        orders = {
            { t = 0.05, kind = "send", from = "p1", to = "p2", percent = 100 },
            { t = 0.05, kind = "send", from = "p2", to = "p1", percent = 100 },
        },
    },
    {
        name = "friendly_diff_target_crossing",
        description = "Two friendly 40-ship fleets crossing at 90 degrees toward different targets",
        duration = 9.0,
        planets = {
            { tag = "s1", owner = "P1", x = 80,  y = 70,  prod = 50, ships = 40 },
            { tag = "s2", owner = "P1", x = 80,  y = 250, prod = 50, ships = 40 },
            { tag = "d1", owner = "N",  x = 360, y = 250, prod = 50, ships = 1000 },
            { tag = "d2", owner = "N",  x = 360, y = 70,  prod = 50, ships = 1000 },
        },
        orders = {
            { t = 0.05, kind = "send", from = "s1", to = "d1", percent = 100 },
            { t = 0.05, kind = "send", from = "s2", to = "d2", percent = 100 },
        },
    },
    {
        name = "multi_redirect_chain",
        description = "35-ship fleet chained through 3 mid-flight redirects + 8-ship redirect around obstacle",
        duration = 11.0,
        planets = {
            { tag = "src",   owner = "P1", x = 80,  y = 160, prod = 50,  ships = 35 },
            { tag = "wp1",   owner = "N",  x = 380, y = 160, prod = 50,  ships = 1000 },
            { tag = "wp2",   owner = "N",  x = 320, y = 50,  prod = 50,  ships = 1000 },
            { tag = "wp3",   owner = "N",  x = 160, y = 270, prod = 50,  ships = 1000 },
            { tag = "small", owner = "P1", x = 80,  y = 270, prod = 30,  ships = 8 },
            { tag = "obs",   owner = "N",  x = 220, y = 160, prod = 100, ships = 500 },
        },
        orders = {
            { t = 0.05, kind = "send",  from = "src",   to = "wp1", percent = 100, fleet_tag = "chain" },
            { t = 0.05, kind = "send",  from = "small", to = "wp1", percent = 100, fleet_tag = "sm" },
            { t = 1.25, kind = "redir", fleet_tag = "chain", to = "wp2" },
            { t = 2.75, kind = "redir", fleet_tag = "chain", to = "wp3" },
            { t = 4.25, kind = "redir", fleet_tag = "chain", to = "wp1" },
            { t = 2.00, kind = "redir", fleet_tag = "sm",    to = "wp2" },
        },
    },
    {
        name = "mini_skirmish_12pl",
        description = "15-second 12-planet symmetric 1v1 scripted skirmish (expansions, tunnels, redirects, combat)",
        duration = 15.0,
        planets = {
            { tag = "h1", owner = "P1", x = 70,  y = 160, prod = 100, ships = 100 },
            { tag = "h2", owner = "P2", x = 410, y = 160, prod = 100, ships = 100 },
            { tag = "a1", owner = "N",  x = 140, y = 80,  prod = 65,  ships = 18 },
            { tag = "a2", owner = "N",  x = 340, y = 240, prod = 65,  ships = 18 },
            { tag = "b1", owner = "N",  x = 140, y = 240, prod = 50,  ships = 12 },
            { tag = "b2", owner = "N",  x = 340, y = 80,  prod = 50,  ships = 12 },
            { tag = "c1", owner = "N",  x = 205, y = 115, prod = 80,  ships = 25 },
            { tag = "c2", owner = "N",  x = 275, y = 205, prod = 80,  ships = 25 },
            { tag = "d1", owner = "N",  x = 205, y = 220, prod = 40,  ships = 10 },
            { tag = "d2", owner = "N",  x = 275, y = 100, prod = 40,  ships = 10 },
            { tag = "m1", owner = "N",  x = 240, y = 55,  prod = 90,  ships = 30 },
            { tag = "m2", owner = "N",  x = 240, y = 265, prod = 90,  ships = 30 },
        },
        orders = {
            -- Opening expansions
            { t = 0.25, kind = "send", from = "h1", to = "a1", percent = 25 },
            { t = 0.25, kind = "send", from = "h2", to = "a2", percent = 25 },
            { t = 0.50, kind = "send", from = "h1", to = "b1", percent = 25 },
            { t = 0.50, kind = "send", from = "h2", to = "b2", percent = 25 },
            { t = 0.75, kind = "send", from = "h1", to = "c1", percent = 60, fleet_tag = "p1_c1" },
            { t = 0.75, kind = "send", from = "h2", to = "c2", percent = 60, fleet_tag = "p2_c2" },
            -- Mid-opening expansion to d1/d2 and front feed
            { t = 3.00, kind = "send", from = "b1", to = "d1", percent = 100 },
            { t = 3.00, kind = "send", from = "b2", to = "d2", percent = 100 },
            { t = 3.50, kind = "send", from = "h1", to = "c1", percent = 70 },
            { t = 3.50, kind = "send", from = "h2", to = "c2", percent = 70 },
            -- Contesting top/bottom high-prod mids with redirect fakeout
            { t = 5.50, kind = "send",  from = "a1", to = "m1", percent = 80, fleet_tag = "p1_m1" },
            { t = 5.50, kind = "send",  from = "a2", to = "m2", percent = 80 },
            { t = 6.00, kind = "send",  from = "c1", to = "m1", percent = 50 },
            { t = 6.00, kind = "send",  from = "c2", to = "d1", percent = 60, fleet_tag = "p2_raid" },
            { t = 7.00, kind = "redir", fleet_tag = "p2_raid", to = "c1" },
            -- Midgame push
            { t = 8.50, kind = "send", from = "h1", to = "c1", percent = 80 },
            { t = 8.50, kind = "send", from = "h2", to = "c2", percent = 80 },
            { t = 9.50, kind = "send", from = "c1", to = "d2", percent = 60 },
            { t = 9.50, kind = "send", from = "c2", to = "d1", percent = 60 },
            { t = 11.00, kind = "send", from = "a1", to = "c1", percent = 75 },
            { t = 11.00, kind = "send", from = "a2", to = "c2", percent = 75 },
        },
    },
}

--------------------------------------------------------------------------------
-- State & Helpers
--------------------------------------------------------------------------------
local PROBE = nil

local function round4(v)
    if v == nil then return 0 end
    return math.floor(v * 10000 + 0.5) / 10000
end

local function ownerCode(owner_n)
    if owner_n == PROBE.u_p1.n then return 1 end
    if owner_n == PROBE.u_p2.n then return 2 end
    return 0
end

local function captureSnapshot(t_now, step_idx)
    local planets = {}
    for idx, tag in ipairs(PROBE.planet_order) do
        local p = PROBE.planets[tag]
        planets[idx] = {
            tag = tag,
            owner = ownerCode(p.owner_n),
            ships = round4(p.ships_value),
            x = round4(p.position_x),
            y = round4(p.position_y),
            r = round4(p.planet_r),
            prod = round4(p.ships_production),
        }
    end

    local fleets = {}
    local raw_fleets = g2.search("fleet")
    table.sort(raw_fleets, function(a, b) return a.n < b.n end)
    for _, f in ipairs(raw_fleets) do
        local target_tag = PROBE.planet_n_to_tag[f.fleet_target] or tostring(f.fleet_target)
        fleets[#fleets + 1] = {
            n = f.n,
            owner = ownerCode(f.owner_n),
            ships = round4(f.fleet_ships),
            x = round4(f.position_x),
            y = round4(f.position_y),
            r = round4(f.fleet_r),
            target = target_tag,
        }
    end

    return {
        step = step_idx,
        t = round4(t_now),
        planets = planets,
        fleets = fleets,
    }
end

local function startScenario(idx)
    local sc = SCENARIOS[idx]
    PROBE.current_idx = idx
    PROBE.current_sc = sc
    PROBE.t = 0.0
    PROBE.next_sample_idx = 0
    PROBE.orders_done = {}
    PROBE.planets = {}
    PROBE.planet_order = {}
    PROBE.planet_n_to_tag = {}
    PROBE.fleets_by_tag = {}
    PROBE.samples = {}
    PROBE.executed_orders = {}

    g2.game_reset()
    g2.view_set(0, 0, 480, 320)

    local u0 = g2.new_user("neutral", 0x666666)
    u0.user_neutral = true
    u0.ships_production_enabled = 0

    local u1 = g2.new_user("P1", 0xff4444)
    local u2 = g2.new_user("P2", 0x4488ff)
    local viewer = g2.new_user("viewer", 0xffffff)
    g2.player = viewer

    PROBE.u_neutral = u0
    PROBE.u_p1 = u1
    PROBE.u_p2 = u2

    local owner_map = { N = u0, P1 = u1, P2 = u2 }
    for i, ps in ipairs(sc.planets) do
        local p = g2.new_planet(owner_map[ps.owner], ps.x, ps.y, ps.prod, ps.ships)
        PROBE.planets[ps.tag] = p
        PROBE.planet_order[i] = ps.tag
        PROBE.planet_n_to_tag[p.n] = ps.tag
    end

    g2.new_label("Physics Probe [" .. idx .. "/" .. #SCENARIOS .. "]: " .. sc.name, 240, 14, 0xffffff)

    -- Record exact t=0.0 initial state (before any physics tick or orders).
    PROBE.samples[#PROBE.samples + 1] = captureSnapshot(0.0, 0)
    PROBE.next_sample_idx = 1

    g2.state = "play"
    g2.speed = 1
    g2.ticks = FAST_TICKS
end

local function executeDueOrders(t_now)
    local sc = PROBE.current_sc
    for i, ord in ipairs(sc.orders) do
        if not PROBE.orders_done[i] and t_now + 1e-6 >= ord.t then
            PROBE.orders_done[i] = true
            if ord.kind == "send" then
                local src = PROBE.planets[ord.from]
                local dst = PROBE.planets[ord.to]
                local f = src:fleet_send(ord.percent, dst)
                if ord.fleet_tag and f then
                    PROBE.fleets_by_tag[ord.fleet_tag] = f
                end
                PROBE.executed_orders[#PROBE.executed_orders + 1] = {
                    t_scheduled = ord.t,
                    t_actual = round4(t_now),
                    kind = "send",
                    from = ord.from,
                    to = ord.to,
                    percent = ord.percent,
                    fleet_tag = ord.fleet_tag,
                    fleet_n = f and f.n or nil,
                }
            elseif ord.kind == "redir" then
                local f = PROBE.fleets_by_tag[ord.fleet_tag]
                local dst = PROBE.planets[ord.to]
                if f and dst then
                    f:fleet_redirect(dst)
                end
                PROBE.executed_orders[#PROBE.executed_orders + 1] = {
                    t_scheduled = ord.t,
                    t_actual = round4(t_now),
                    kind = "redir",
                    fleet_tag = ord.fleet_tag,
                    fleet_n = f and f.n or nil,
                    to = ord.to,
                }
            end
        end
    end
end

local function finishAllScenarios()
    PROBE.finished = true
    g2.speed = 1
    g2.ticks = 1

    local payload = {
        format_version = 1,
        source = "galcon2_mod_physics_probe",
        sample_dt = SAMPLE_DT,
        scenarios = PROBE.results,
    }
    local encoded = json.encode(payload)
    g2.data = encoded

    -- Also emit chunked lines to cuzcode.log / stdout so Python can extract cleanly.
    local chunk_size = 750
    local total_chunks = math.ceil(#encoded / chunk_size)
    print("G2_PROBE_BEGIN:" .. total_chunks)
    for i = 1, total_chunks do
        local s = (i - 1) * chunk_size + 1
        local e = math.min(#encoded, i * chunk_size)
        print("G2_PROBE_CHUNK:" .. i .. ":" .. string.sub(encoded, s, e))
    end
    print("G2_PROBE_END:" .. #encoded)
    -- Flush stdio buffer (>4 KB) so cuzcode.log has the full dump immediately without quitting G2.
    local pad = string.rep(".", 250)
    for i = 1, 20 do
        print("G2_PROBE_FLUSH:" .. i .. ":" .. pad)
    end

    g2.html = [[
        <table>
            <tr><td><h1>Physics Probe Complete!</h1></td></tr>
            <tr><td><p>Ran ]] .. #SCENARIOS .. [[ deterministic G2 physics scenarios.</p></td></tr>
            <tr><td><p>JSON size: ]] .. #encoded .. [[ bytes (saved to g2.data &amp; cuzcode.log).</p></td></tr>
            <tr><td><p>Run in terminal: python -m probes.verify_physics --from-log</p></td></tr>
            <tr><td><input type='button' value='Re-run Probe' onclick='rerun' /></td></tr>
            <tr><td><input type='button' value='Quit' onclick='quit' /></td></tr>
        </table>
    ]]
    g2.state = "pause"
end

--------------------------------------------------------------------------------
-- Galcon 2 Lifecycle Hooks
--------------------------------------------------------------------------------
function init()
    PROBE = {
        current_idx = 0,
        current_sc = nil,
        t = 0.0,
        next_sample_idx = 0,
        finished = false,
        results = {},
    }
    startScenario(1)
end

function loop(t)
    if not PROBE or PROBE.finished then
        return
    end

    PROBE.t = PROBE.t + t

    -- Record snapshot on every SAMPLE_DT boundary, then issue any due orders at that boundary.
    local target_t = PROBE.next_sample_idx * SAMPLE_DT
    if PROBE.t + 1e-6 >= target_t then
        PROBE.samples[#PROBE.samples + 1] = captureSnapshot(PROBE.t, PROBE.next_sample_idx)
        executeDueOrders(PROBE.t)
        -- Advance past any skipped boundaries if a frame hitched so future samples stay aligned.
        while PROBE.next_sample_idx * SAMPLE_DT <= PROBE.t + 1e-6 do
            PROBE.next_sample_idx = PROBE.next_sample_idx + 1
        end
    end

    if PROBE.t >= PROBE.current_sc.duration then
        local sc = PROBE.current_sc
        PROBE.results[#PROBE.results + 1] = {
            name = sc.name,
            description = sc.description,
            duration = sc.duration,
            sample_dt = SAMPLE_DT,
            initial_planets = sc.planets,
            orders = PROBE.executed_orders,
            samples = PROBE.samples,
        }
        if PROBE.current_idx < #SCENARIOS then
            startScenario(PROBE.current_idx + 1)
        else
            finishAllScenarios()
        end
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
