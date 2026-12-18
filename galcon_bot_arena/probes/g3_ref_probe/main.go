package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"slices"
	"sort"
	"time"

	"github.com/philhassey/galconai/sim/bot"
	"github.com/philhassey/galconai/sim/galcon"
	"github.com/philhassey/galconai/sim/game"
	"github.com/philhassey/galconai/sim/philgen"
)

type PlanetSpec struct {
	Tag   string  `json:"tag"`
	Owner string  `json:"owner"`
	X     float64 `json:"x"`
	Y     float64 `json:"y"`
	Prod  float64 `json:"prod"`
	Ships float64 `json:"ships"`
}

type OrderSpec struct {
	T        float64 `json:"t"`
	Kind     string  `json:"kind"`
	From     string  `json:"from,omitempty"`
	To       string  `json:"to"`
	Percent  float64 `json:"percent,omitempty"`
	FleetTag string  `json:"fleet_tag,omitempty"`
}

type ScenarioSpec struct {
	Name        string       `json:"name"`
	Description string       `json:"description"`
	Duration    float64      `json:"duration"`
	Planets     []PlanetSpec `json:"planets"`
	Orders      []OrderSpec  `json:"orders"`
}

type InputPayload struct {
	SampleDt  float64        `json:"sample_dt"`
	Runs      int            `json:"runs"`
	Scenarios []ScenarioSpec `json:"scenarios"`
}

type ExecutedOrder struct {
	TScheduled float64 `json:"t_scheduled"`
	TActual    float64 `json:"t_actual"`
	Kind       string  `json:"kind"`
	From       string  `json:"from,omitempty"`
	To         string  `json:"to"`
	Percent    float64 `json:"percent,omitempty"`
	FleetTag   string  `json:"fleet_tag,omitempty"`
	Accepted   bool    `json:"accepted"`
}

type PlanetSnap struct {
	Tag   string  `json:"tag"`
	Owner int     `json:"owner"`
	Ships float64 `json:"ships"`
	X     float64 `json:"x"`
	Y     float64 `json:"y"`
	R     float64 `json:"r"`
	Prod  float64 `json:"prod"`
}

type FleetSnap struct {
	N      uint64  `json:"n"`
	Owner  int     `json:"owner"`
	Ships  float64 `json:"ships"`
	X      float64 `json:"x"`
	Y      float64 `json:"y"`
	R      float64 `json:"r"`
	Target string  `json:"target"`
	Units  int     `json:"units,omitempty"`
}

type SampleSnap struct {
	Step    int          `json:"step"`
	T       float64      `json:"t"`
	Planets []PlanetSnap `json:"planets"`
	Fleets  []FleetSnap  `json:"fleets"`
}

type ScenarioTrace struct {
	Name           string        `json:"name"`
	Description    string        `json:"description"`
	Duration       float64       `json:"duration"`
	SampleDt       float64       `json:"sample_dt"`
	InitialPlanets []PlanetSpec  `json:"initial_planets"`
	Orders         []ExecutedOrder `json:"orders"`
	Samples        []SampleSnap  `json:"samples"`
}

type TracePayload struct {
	FormatVersion int             `json:"format_version"`
	Source        string          `json:"source"`
	SampleDt      float64         `json:"sample_dt"`
	Scenarios     []ScenarioTrace `json:"scenarios"`
}

type MetricSummary struct {
	Mean  float64   `json:"mean"`
	Std   float64   `json:"std"`
	Min   float64   `json:"min"`
	Max   float64   `json:"max"`
	Count int       `json:"count"`
	Vals  []float64 `json:"vals,omitempty"`
}

type ScenarioStats struct {
	Name               string         `json:"name"`
	Runs               int            `json:"runs"`
	TargetTag          string         `json:"target_tag"`
	FirstArrivalT      *MetricSummary `json:"first_arrival_t,omitempty"`
	LastArrivalT       *MetricSummary `json:"last_arrival_t,omitempty"`
	FinalDstShips      *MetricSummary `json:"final_dst_ships,omitempty"`
	LaunchFleetRadius  *MetricSummary `json:"launch_fleet_radius,omitempty"`
	Sample1FleetRadius *MetricSummary `json:"sample1_fleet_radius,omitempty"`
	LaunchUnits        int            `json:"launch_units"`
	OrdersAccepted     int            `json:"orders_accepted"`
	OrdersRefused      int            `json:"orders_refused"`
}

type StatsPayload struct {
	Runs      int             `json:"runs"`
	Scenarios []ScenarioStats `json:"scenarios"`
}

func round4(v float64) float64 {
	return math.Round(v*10000.0) / 10000.0
}

func summarize(vals []float64) *MetricSummary {
	if len(vals) == 0 {
		return nil
	}
	sum := 0.0
	mn, mx := vals[0], vals[0]
	for _, v := range vals {
		sum += v
		if v < mn {
			mn = v
		}
		if v > mx {
			mx = v
		}
	}
	mean := sum / float64(len(vals))
	varSq := 0.0
	for _, v := range vals {
		d := v - mean
		varSq += d * d
	}
	std := math.Sqrt(varSq / float64(len(vals)))
	return &MetricSummary{
		Mean:  round4(mean),
		Std:   round4(std),
		Min:   round4(mn),
		Max:   round4(mx),
		Count: len(vals),
		Vals:  vals,
	}
}

type runResult struct {
	trace              ScenarioTrace
	launchFleetRadius  []float64
	sample1FleetRadius []float64
	launchUnits        int
	ordersAccepted     int
	ordersRefused      int
}

func runScenario(sc ScenarioSpec, sampleDt float64) runResult {
	w := galcon.New()
	uNeutral := w.Add(galcon.Item{Type: galcon.UserType})
	uP1 := w.Add(galcon.Item{Type: galcon.UserType, Production: 1, V: 1})
	uP1.Team = uP1.N
	uP2 := w.Add(galcon.Item{Type: galcon.UserType, Production: 1, V: 1})
	uP2.Team = uP2.N

	ownerStrToID := map[string]galcon.ID{
		"N":  uNeutral.N,
		"P1": uP1.N,
		"P2": uP2.N,
	}
	ownerIDToInt := map[galcon.ID]int{
		uNeutral.N: 0,
		uP1.N:      1,
		uP2.N:      2,
	}

	tagOrder := make([]string, len(sc.Planets))
	planetsByTag := make(map[string]*galcon.Item, len(sc.Planets))
	pidToTag := make(map[galcon.ID]string, len(sc.Planets))
	for i, ps := range sc.Planets {
		ownerID, ok := ownerStrToID[ps.Owner]
		if !ok {
			panic(fmt.Sprintf("unknown owner %q in scenario %q", ps.Owner, sc.Name))
		}
		rad := galcon.ProductionToRadius(ps.Prod)
		p := w.Add(galcon.Item{
			Type:       galcon.PlanetType,
			X:          ps.X,
			Y:          ps.Y,
			Radius:     rad,
			Production: ps.Prod,
			Ships:      ps.Ships,
			Owner:      ownerID,
			Region:     0,
		})
		tagOrder[i] = ps.Tag
		planetsByTag[ps.Tag] = p
		pidToTag[p.N] = ps.Tag
	}

	nSteps := int(math.Round(sc.Duration/sampleDt)) + 1
	ordersByStep := make(map[int][]OrderSpec)
	for _, ord := range sc.Orders {
		idx := int(math.Round(ord.T / sampleDt))
		ordersByStep[idx] = append(ordersByStep[idx], ord)
	}

	substeps := max(1, int(math.Round(sampleDt*60.0)))
	subDt := time.Second / 60

	fleetTagToID := make(map[string]galcon.ID)
	var executedOrders []ExecutedOrder
	samples := make([]SampleSnap, 0, nSteps)

	var launchRadii []float64
	var sample1Radii []float64
	pendingSample1 := make(map[galcon.ID]bool)
	firstUnits := 0
	acceptedCount := 0
	refusedCount := 0

	snapshot := func(stepIdx int, tNow float64) SampleSnap {
		psnaps := make([]PlanetSnap, len(tagOrder))
		for i, tag := range tagOrder {
			p := planetsByTag[tag]
			psnaps[i] = PlanetSnap{
				Tag:   tag,
				Owner: ownerIDToInt[p.Owner],
				Ships: round4(p.Ships),
				X:     round4(p.X),
				Y:     round4(p.Y),
				R:     round4(p.Radius),
				Prod:  round4(p.Production),
			}
		}
		var fids []galcon.ID
		for fid, item := range w.Items {
			if item.Type == galcon.FleetType {
				fids = append(fids, fid)
			}
		}
		slices.Sort(fids)
		fsnaps := make([]FleetSnap, 0, len(fids))
		for _, fid := range fids {
			f := w.Items[fid]
			if pendingSample1[fid] {
				sample1Radii = append(sample1Radii, f.Radius)
				delete(pendingSample1, fid)
			}
			fsnaps = append(fsnaps, FleetSnap{
				N:      uint64(f.N),
				Owner:  ownerIDToInt[f.Owner],
				Ships:  round4(f.Ships),
				X:      round4(f.X),
				Y:      round4(f.Y),
				R:      round4(f.Radius),
				Target: pidToTag[f.Target],
				Units:  int(math.Round(f.Units)),
			})
		}
		return SampleSnap{
			Step:    stepIdx,
			T:       round4(tNow),
			Planets: psnaps,
			Fleets:  fsnaps,
		}
	}

	for stepIdx := 0; stepIdx < nSteps; stepIdx++ {
		tNow := float64(stepIdx) * sampleDt
		samples = append(samples, snapshot(stepIdx, tNow))
		if stepIdx == nSteps-1 {
			break
		}

		for _, ord := range ordersByStep[stepIdx] {
			switch ord.Kind {
			case "send":
				src := planetsByTag[ord.From]
				dst := planetsByTag[ord.To]
				if src == nil || dst == nil {
					panic(fmt.Sprintf("missing planet in order %+v", ord))
				}
				accepted := false
				if src.Owner != uNeutral.N && ord.Percent > 0 && ord.Percent <= 100 {
					ships := src.Ships * ord.Percent / 100.0
					if ships >= 1.0 {
						accepted = true
						src.Ships -= ships
						f := &galcon.Item{N: w.NewFleetID(src.Owner)}
						w.Items[f.N] = f
						galcon.Launch(w, f, src.Owner, ships, src.N, dst.N)
						if ord.FleetTag != "" {
							fleetTagToID[ord.FleetTag] = f.N
						}
						// Compute exact spread radius immediately after Launch (6.0 + ((maxx-minx)+(maxy-miny))/5.0)
						minx, miny := 99999.0, 99999.0
						maxx, maxy := -99999.0, -99999.0
						for _, u := range w.Items {
							if u.Type == galcon.UnitType && u.Parent == f.N {
								minx = min(minx, u.X)
								miny = min(miny, u.Y)
								maxx = max(maxx, u.X)
								maxy = max(maxy, u.Y)
							}
						}
						spreadR := 6.0 + ((maxx-minx)+(maxy-miny))/5.0
						launchRadii = append(launchRadii, spreadR)
						pendingSample1[f.N] = true
						if firstUnits == 0 {
							firstUnits = int(math.Round(f.Units))
						}
					}
				}
				if accepted {
					acceptedCount++
				} else {
					refusedCount++
				}
				executedOrders = append(executedOrders, ExecutedOrder{
					TScheduled: ord.T,
					TActual:    round4(tNow),
					Kind:       "send",
					From:       ord.From,
					To:         ord.To,
					Percent:    ord.Percent,
					FleetTag:   ord.FleetTag,
					Accepted:   accepted,
				})
			case "redir":
				dst := planetsByTag[ord.To]
				accepted := false
				if dst != nil {
					if fid, ok := fleetTagToID[ord.FleetTag]; ok {
						if f, exists := w.Items[fid]; exists && f.Type == galcon.FleetType {
							galcon.Redirect(w, f, dst.N)
							accepted = true
						}
					}
				}
				if accepted {
					acceptedCount++
				} else {
					refusedCount++
				}
				executedOrders = append(executedOrders, ExecutedOrder{
					TScheduled: ord.T,
					TActual:    round4(tNow),
					Kind:       "redir",
					FleetTag:   ord.FleetTag,
					To:         ord.To,
					Accepted:   accepted,
				})
			default:
				panic(fmt.Sprintf("unknown order kind %q", ord.Kind))
			}
		}

		for range substeps {
			galcon.Step(w, subDt)
		}
	}

	return runResult{
		trace: ScenarioTrace{
			Name:           sc.Name,
			Description:    sc.Description,
			Duration:       sc.Duration,
			SampleDt:       sampleDt,
			InitialPlanets: sc.Planets,
			Orders:         executedOrders,
			Samples:        samples,
		},
		launchFleetRadius:  launchRadii,
		sample1FleetRadius: sample1Radii,
		launchUnits:        firstUnits,
		ordersAccepted:     acceptedCount,
		ordersRefused:      refusedCount,
	}
}

func neutralArrivalWindow(samples []SampleSnap, tag string) (firstT *float64, lastT *float64) {
	var prevShips *float64
	var prevOwner *int
	for _, s := range samples {
		for _, p := range s.Planets {
			if p.Tag != tag {
				continue
			}
			if prevShips != nil {
				if p.Owner != *prevOwner || (*prevOwner == 0 && math.Abs(p.Ships-*prevShips) > 1e-3) {
					tVal := s.T
					if firstT == nil {
						firstT = &tVal
					}
					lastVal := s.T
					lastT = &lastVal
				}
			}
			ps := p.Ships
			po := p.Owner
			prevShips = &ps
			prevOwner = &po
			break
		}
	}
	return firstT, lastT
}

func pickTargetTag(sc ScenarioSpec) string {
	for _, p := range sc.Planets {
		if p.Tag == "dst" || p.Tag == "sink" || p.Tag == "mid1" || p.Tag == "dstA" {
			return p.Tag
		}
	}
	for _, p := range sc.Planets {
		if p.Owner == "N" {
			return p.Tag
		}
	}
	return sc.Planets[len(sc.Planets)-1].Tag
}

func runOracleCheck() {
	fmt.Println("=== philgen Seed=2, 12p Asymmetric ===")
	g := galcon.New()
	g.Add(galcon.Item{Type: galcon.UserType})
	owners := []galcon.ID{
		g.Add(galcon.Item{Type: galcon.UserType}).N,
		g.Add(galcon.Item{Type: galcon.UserType}).N,
	}
	x, y, w, h := philgen.Generate(g, owners, philgen.Config{Planets: 12, Symmetric: false, Seed: 2})
	fmt.Printf("Bounds: x=%.2f y=%.2f w=%.2f h=%.2f\n", x, y, w, h)
	var planets []galcon.Item
	for _, o := range g.Items {
		if o.Type == galcon.PlanetType {
			planets = append(planets, *o)
		}
	}
	sort.Slice(planets, func(i, j int) bool {
		if planets[i].X != planets[j].X {
			return planets[i].X < planets[j].X
		}
		return planets[i].Y < planets[j].Y
	})
	for _, p := range planets {
		kind := "N "
		if p.Owner == owners[0] {
			kind = "P1"
		} else if p.Owner == owners[1] {
			kind = "P2"
		}
		fmt.Printf("  id=%2d owner=%s x=%6.1f y=%6.1f prod=%5.1f ships=%5.1f r=%6.3f\n",
			p.N, kind, p.X, p.Y, p.Production, p.Ships, p.Radius)
	}

	fmt.Println("\n=== pvp-predict (game + bot) Seed=2, 12p Asymmetric, 10s sample ===")
	gm := game.New(game.Config{Planets: 12, Symmetric: false, Seed: 2})
	bots := []*bot.Bot{
		{User: gm.Players[0], ActionsPerSecond: 1.0},
		{User: gm.Players[1], ActionsPerSecond: 1.0},
	}
	prevFleets := map[galcon.ID]bool{}
	for step := 0; step < 10*game.TicksPerSecond && !gm.Done; step++ {
		gm.Step()
		for _, b := range bots {
			b.Update(gm)
		}
		var newIDs []galcon.ID
		for id, it := range gm.World.Items {
			if it.Type == galcon.FleetType && !prevFleets[id] {
				prevFleets[id] = true
				newIDs = append(newIDs, id)
			}
		}
		slices.Sort(newIDs)
		for _, id := range newIDs {
			f := gm.World.Items[id]
			pIdx := 1
			if f.Owner == gm.Players[1] {
				pIdx = 2
			}
			fmt.Printf("  t=%5.3fs P%d launch fleet=%d src=%d dst=%d ships=%.2f units=%.0f\n",
				gm.T, pIdx, f.N, f.Source, f.Target, f.Ships, f.Units)
		}
	}
	var p1Ships, p2Ships float64
	var p1Planets, p2Planets int
	for _, it := range gm.World.Items {
		if it.Type == galcon.PlanetType {
			if it.Owner == gm.Players[0] {
				p1Planets++
				p1Ships += it.Ships
			} else if it.Owner == gm.Players[1] {
				p2Planets++
				p2Ships += it.Ships
			}
		} else if it.Type == galcon.FleetType {
			if it.Owner == gm.Players[0] {
				p1Ships += it.Ships
			} else if it.Owner == gm.Players[1] {
				p2Ships += it.Ships
			}
		}
	}
	fmt.Printf("  At t=%.3fs: P1 planets=%d ships=%.2f | P2 planets=%d ships=%.2f\n",
		gm.T, p1Planets, p1Ships, p2Planets, p2Ships)
}

func main() {
	inPath := flag.String("in", "", "Input scenarios JSON path (defaults to stdin)")
	outPath := flag.String("out", "", "Output trace JSON path (defaults to stdout)")
	statsPath := flag.String("stats-out", "", "Output 5-run stats JSON path")
	oracleCheck := flag.Bool("oracle-check", false, "Print philgen seed=2 12p and pvp-predict sample trace")
	flag.Parse()

	if *oracleCheck {
		runOracleCheck()
		if *inPath == "" {
			return
		}
	}

	var inBytes []byte
	var err error
	if *inPath != "" {
		inBytes, err = os.ReadFile(*inPath)
	} else {
		inBytes, err = os.ReadFile("/dev/stdin")
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "read input: %v\n", err)
		os.Exit(1)
	}

	var inp InputPayload
	if err := json.Unmarshal(inBytes, &inp); err != nil {
		fmt.Fprintf(os.Stderr, "parse input: %v\n", err)
		os.Exit(1)
	}
	if inp.SampleDt <= 0 {
		inp.SampleDt = 0.05
	}
	if inp.Runs <= 0 {
		inp.Runs = 5
	}

	traceOut := TracePayload{
		FormatVersion: 1,
		Source:        "g3_phil_reference",
		SampleDt:      inp.SampleDt,
		Scenarios:     make([]ScenarioTrace, 0, len(inp.Scenarios)),
	}
	statsOut := StatsPayload{
		Runs:      inp.Runs,
		Scenarios: make([]ScenarioStats, 0, len(inp.Scenarios)),
	}

	for _, sc := range inp.Scenarios {
		targetTag := pickTargetTag(sc)
		var firstArrs, lastArrs, finalShips, launchRs, sample1Rs []float64
		var run0 runResult
		for r := 0; r < inp.Runs; r++ {
			res := runScenario(sc, inp.SampleDt)
			if r == 0 {
				run0 = res
			}
			ft, lt := neutralArrivalWindow(res.trace.Samples, targetTag)
			if ft != nil {
				firstArrs = append(firstArrs, *ft)
			}
			if lt != nil {
				lastArrs = append(lastArrs, *lt)
			}
			lastSnap := res.trace.Samples[len(res.trace.Samples)-1]
			for _, p := range lastSnap.Planets {
				if p.Tag == targetTag {
					finalShips = append(finalShips, p.Ships)
					break
				}
			}
			if len(res.launchFleetRadius) > 0 {
				launchRs = append(launchRs, res.launchFleetRadius[0])
			}
			if len(res.sample1FleetRadius) > 0 {
				sample1Rs = append(sample1Rs, res.sample1FleetRadius[0])
			}
		}
		traceOut.Scenarios = append(traceOut.Scenarios, run0.trace)
		statsOut.Scenarios = append(statsOut.Scenarios, ScenarioStats{
			Name:               sc.Name,
			Runs:               inp.Runs,
			TargetTag:          targetTag,
			FirstArrivalT:      summarize(firstArrs),
			LastArrivalT:       summarize(lastArrs),
			FinalDstShips:      summarize(finalShips),
			LaunchFleetRadius:  summarize(launchRs),
			Sample1FleetRadius: summarize(sample1Rs),
			LaunchUnits:        run0.launchUnits,
			OrdersAccepted:     run0.ordersAccepted,
			OrdersRefused:      run0.ordersRefused,
		})
	}

	outBytes, err := json.MarshalIndent(traceOut, "", "  ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "marshal trace: %v\n", err)
		os.Exit(1)
	}
	if *outPath != "" {
		if err := os.WriteFile(*outPath, outBytes, 0644); err != nil {
			fmt.Fprintf(os.Stderr, "write trace: %v\n", err)
			os.Exit(1)
		}
	} else {
		fmt.Println(string(outBytes))
	}

	if *statsPath != "" {
		sb, err := json.MarshalIndent(statsOut, "", "  ")
		if err != nil {
			fmt.Fprintf(os.Stderr, "marshal stats: %v\n", err)
			os.Exit(1)
		}
		if err := os.WriteFile(*statsPath, sb, 0644); err != nil {
			fmt.Fprintf(os.Stderr, "write stats: %v\n", err)
			os.Exit(1)
		}
	}

	fmt.Fprintf(os.Stderr, "\n=== Go G3 Reference (%d-run summary) ===\n", inp.Runs)
	fmt.Fprintf(os.Stderr, "%-28s %-6s %13s %13s %15s %13s %5s %7s\n",
		"Scenario", "Target", "FirstArr(s)", "LastArr(s)", "FinalShips", "LaunchR", "Units", "Acc/Ref")
	for _, st := range statsOut.Scenarios {
		fmtMetric := func(m *MetricSummary, w int) string {
			if m == nil {
				return fmt.Sprintf("%*s", w, "n/a")
			}
			return fmt.Sprintf("%6.2f+-%.2f", m.Mean, m.Std)
		}
		fmtShips := "n/a"
		if st.FinalDstShips != nil {
			fmtShips = fmt.Sprintf("%7.2f+-%.2f", st.FinalDstShips.Mean, st.FinalDstShips.Std)
		}
		fmt.Fprintf(os.Stderr, "%-28s %-6s %13s %13s %15s %13s %5d %3d/%-3d\n",
			st.Name,
			st.TargetTag,
			fmtMetric(st.FirstArrivalT, 13),
			fmtMetric(st.LastArrivalT, 13),
			fmtShips,
			fmtMetric(st.LaunchFleetRadius, 13),
			st.LaunchUnits,
			st.OrdersAccepted,
			st.OrdersRefused,
		)
	}
}
