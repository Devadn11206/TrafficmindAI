import { useEffect, useState } from 'react';
import { FileText, X } from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { EmptyState } from '../components/common/EmptyState';
import { SkeletonCard, SkeletonKpiRow } from '../components/common/SkeletonCard';
import { useGlobalFilters } from '../context/FilterContext';
import { apiClient } from '../services/api';
import type {
  ComplianceSummary,
  ShiftSummaryReport,
  TrafficAnalytics,
  VehicleCountAnalytics,
  ViolationAnalytics,
} from '../types/traffic';

export function TrafficAnalyticsPage() {
  const { filters } = useGlobalFilters();
  const camId = filters.cameraId ? Number(filters.cameraId) : undefined;
  const intId = filters.intersectionId ? Number(filters.intersectionId) : undefined;

  const [loading, setLoading] = useState(true);
  const [traffic, setTraffic] = useState<TrafficAnalytics | null>(null);
  const [compliance, setCompliance] = useState<ComplianceSummary | null>(null);
  const [violations, setViolations] = useState<ViolationAnalytics | null>(null);
  const [vehicles, setVehicles] = useState<VehicleCountAnalytics | null>(null);
  const [shiftReport, setShiftReport] = useState<ShiftSummaryReport | null>(null);

  const handleOpenShiftReport = () => {
    apiClient
      .getShiftReport({
        cameraId: camId,
        intersectionId: intId,
        dateFrom: filters.dateFrom || undefined,
        dateTo: filters.dateTo || undefined,
      })
      .then(setShiftReport)
      .catch(() => {});
  };

  const handleDownloadShiftJson = () => {
    if (!shiftReport) return;
    const blob = new Blob([JSON.stringify(shiftReport, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'trafficmind_shift_report.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  useEffect(() => {
    let active = true;
    setLoading(true);
    Promise.all([
      apiClient.getTrafficAnalytics(camId, intId),
      apiClient.getComplianceAnalytics(camId, intId),
      apiClient.getViolationAnalytics({
        cameraId: camId,
        intersectionId: intId,
        dateFrom: filters.dateFrom || undefined,
        dateTo: filters.dateTo || undefined,
      }),
      apiClient.getVehicleAnalytics(undefined, camId, intId),
    ])
      .then(([tr, comp, vio, veh]) => {
        if (!active) return;
        setTraffic(tr);
        setCompliance(comp);
        setViolations(vio);
        setVehicles(veh);
      })
      .catch(() => {})
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [camId, intId, filters.dateFrom, filters.dateTo]);

  const speedBins = Object.entries(traffic?.speed_distribution_bins ?? {}).map(([bin, count]) => ({
    bin: `${bin} km/h`,
    count,
  }));

  const laneCounts = Object.entries(vehicles?.by_lane ?? {}).map(([lane, count]) => ({
    lane,
    count,
  }));

  const vioCats = Object.entries(violations?.by_type ?? {}).map(([type, count]) => ({
    type: type.replace(/_/g, ' '),
    count,
  }));

  const complianceBars = [
    {
      role: 'Rider Helmet',
      pct: compliance?.rider_helmet_compliance_pct ?? 0,
      hasData: compliance?.rider_helmet_compliance_pct !== null && compliance?.rider_helmet_compliance_pct !== undefined,
    },
    {
      role: 'Passenger Helmet',
      pct: compliance?.passenger_helmet_compliance_pct ?? 0,
      hasData:
        compliance?.passenger_helmet_compliance_pct !== null &&
        compliance?.passenger_helmet_compliance_pct !== undefined,
    },
    {
      role: 'Driver Seatbelt',
      pct: compliance?.driver_seatbelt_compliance_pct ?? 0,
      hasData:
        compliance?.driver_seatbelt_compliance_pct !== null &&
        compliance?.driver_seatbelt_compliance_pct !== undefined,
    },
    {
      role: 'Front Pass. Seatbelt',
      pct: compliance?.passenger_seatbelt_compliance_pct ?? 0,
      hasData:
        compliance?.passenger_seatbelt_compliance_pct !== null &&
        compliance?.passenger_seatbelt_compliance_pct !== undefined,
    },
  ];

  const onlineCams =
    traffic?.camera_health.filter((c) => c.operational_status === 'online').length ?? 0;
  const totalCams = traffic?.camera_health.length ?? 0;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-slate-900">Traffic & Compliance Analytics</h1>
          <p className="text-xs text-slate-500">
            Hourly volume, peak congestion, occupant compliance breakdown, lane counts, and speed histogram
          </p>
        </div>
        <button
          type="button"
          onClick={handleOpenShiftReport}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded bg-slate-900 text-white hover:bg-slate-800"
        >
          <FileText className="h-3.5 w-3.5" />
          <span>Generate Shift Summary Report</span>
        </button>
      </div>

      {/* Peak Congestion & Intersection Throughput Summary Cards */}
      {loading ? (
        <SkeletonKpiRow count={5} />
      ) : (
        <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
          <div className="bg-white border border-slate-200 rounded-md p-3.5">
            <div className="text-[11px] font-medium text-slate-500 uppercase">Counted Volume</div>
            <div className="text-2xl font-semibold text-slate-900 tabular-nums mt-1">
              {traffic?.total_counted_volume ?? 0}
            </div>
            <div className="text-[11px] text-slate-500 mt-0.5">Deduplicated crossings</div>
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-3.5">
            <div className="text-[11px] font-medium text-slate-500 uppercase">Peak Hour</div>
            <div className="text-2xl font-semibold text-blue-600 tabular-nums mt-1">
              {traffic?.peak_congestion_hour ?? 'N/A'}
            </div>
            <div className="text-[11px] text-slate-500 mt-0.5">Highest traffic density</div>
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-3.5">
            <div className="text-[11px] font-medium text-slate-500 uppercase">Avg Throughput</div>
            <div className="text-2xl font-semibold text-slate-900 tabular-nums mt-1">
              {traffic?.avg_throughput_vehicles_per_hour ?? 0}
            </div>
            <div className="text-[11px] text-slate-500 mt-0.5">Vehicles / active hour</div>
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-3.5">
            <div className="text-[11px] font-medium text-slate-500 uppercase">Avg Calibrated Speed</div>
            <div className="text-2xl font-semibold text-slate-900 tabular-nums mt-1">
              {traffic?.avg_speed_kmph !== null && traffic?.avg_speed_kmph !== undefined
                ? `${traffic.avg_speed_kmph} km/h`
                : 'N/A'}
            </div>
            <div className="text-[11px] text-slate-500 mt-0.5">Ground-plane homography</div>
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-3.5">
            <div className="text-[11px] font-medium text-slate-500 uppercase">Camera Uptime</div>
            <div className="text-2xl font-semibold text-emerald-600 tabular-nums mt-1">
              {onlineCams} / {totalCams}
            </div>
            <div className="text-[11px] text-slate-500 mt-0.5">Operational cameras</div>
          </div>
        </div>
      )}

      {loading ? (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <SkeletonCard rows={6} />
          <SkeletonCard rows={6} />
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {/* Hourly Traffic Volume */}
          <div className="bg-white border border-slate-200 rounded-md p-4">
            <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide mb-3">
              Hourly Traffic Volume & Density
            </h2>
            {!traffic || traffic.hourly_volume.length === 0 ? (
              <EmptyState
                title="No hourly volume data"
                description="Process a traffic video in Live Monitoring to populate hourly volume."
              />
            ) : traffic.hourly_volume.length === 1 ? (
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={traffic.hourly_volume}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="hour" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} allowDecimals={false} />
                    <Tooltip />
                    <Bar dataKey="volume" fill="#2563EB" radius={[4, 4, 0, 0]} maxBarSize={56} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={traffic.hourly_volume}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="hour" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} allowDecimals={false} />
                    <Tooltip />
                    <Area
                      type="monotone"
                      dataKey="volume"
                      stroke="#2563EB"
                      fill="#DBEAFE"
                      strokeWidth={2}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          {/* Occupant Role Compliance Breakdown */}
          <div className="bg-white border border-slate-200 rounded-md p-4">
            <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide mb-3">
              Helmet & Seatbelt Compliance by Occupant Role (%)
            </h2>
            {complianceBars.every((b) => !b.hasData) ? (
              <EmptyState
                title="No occupant compliance records"
                description="Compliance percentages exclude uncertain and not-applicable labels."
              />
            ) : (
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={complianceBars}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="role" tick={{ fontSize: 10 }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} tickFormatter={(v: number) => `${v}%`} />
                    <Tooltip formatter={(value: number) => [`${value}%`, 'Compliance']} />
                    <Bar dataKey="pct" radius={[3, 3, 0, 0]}>
                      {complianceBars.map((entry) => (
                        <Cell
                          key={entry.role}
                          fill={entry.pct >= 80 ? '#16A34A' : entry.pct >= 50 ? '#D97706' : '#DC2626'}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          {/* Vehicle Speed Distribution Histogram */}
          <div className="bg-white border border-slate-200 rounded-md p-4">
            <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide mb-3">
              Vehicle Speed Distribution (km/h)
            </h2>
            {speedBins.every((b) => b.count === 0) ? (
              <EmptyState
                title="No calibrated speed readings"
                description="Calibrate a camera's 4-point road homography in Camera & Lane Config to enable speed estimation."
              />
            ) : (
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={speedBins}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="bin" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} allowDecimals={false} />
                    <Tooltip />
                    <Bar dataKey="count" fill="#2563EB" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          {/* Violations by Category & Lane Counts */}
          <div className="bg-white border border-slate-200 rounded-md p-4">
            <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide mb-3">
              Violations by Category ({violations?.total_violations ?? 0}) & Lane Volume
            </h2>
            {vioCats.length === 0 && laneCounts.length === 0 ? (
              <EmptyState
                title="No violation or lane data"
                description="Violations and lane-level counts will appear once videos are analyzed."
              />
            ) : (
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={vioCats.length > 0 ? vioCats : laneCounts}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis
                      dataKey={vioCats.length > 0 ? 'type' : 'lane'}
                      tick={{ fontSize: 10 }}
                      tickFormatter={(v: string) =>
                        v.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())
                      }
                    />
                    <YAxis tick={{ fontSize: 11 }} allowDecimals={false} />
                    <Tooltip />
                    <Bar
                      dataKey="count"
                      fill={vioCats.length > 0 ? '#DC2626' : '#16A34A'}
                      radius={[3, 3, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        </div>
      )}

      {shiftReport && (
        <div
          className="fixed inset-0 z-50 bg-black/60 flex items-center justify-center p-4"
          onClick={() => setShiftReport(null)}
        >
          <div
            className="bg-white rounded-md max-w-3xl w-full max-h-[85vh] overflow-y-auto p-5 space-y-3"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-slate-200 pb-2">
              <span className="text-sm font-semibold text-slate-900">Shift Summary Report</span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handleDownloadShiftJson}
                  className="px-2.5 py-1 text-xs rounded border border-slate-200 text-slate-700 hover:bg-slate-50"
                >
                  Download JSON
                </button>
                <button
                  type="button"
                  onClick={() => window.print()}
                  className="px-2.5 py-1 text-xs rounded bg-slate-900 text-white hover:bg-slate-800"
                >
                  Print / Save PDF
                </button>
                <button
                  type="button"
                  onClick={() => setShiftReport(null)}
                  className="p-1 rounded hover:bg-slate-100 text-slate-500"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>
            <div
              className="border border-slate-200 rounded p-4 bg-white"
              dangerouslySetInnerHTML={{ __html: shiftReport.html_summary }}
            />
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-1">
              {!complianceBars.every((b) => !b.hasData) && (
                <div className="border border-slate-200 rounded p-3 bg-slate-50">
                  <div className="text-[11px] font-semibold text-slate-700 uppercase mb-2">
                    Compliance by Occupant Role (%)
                  </div>
                  <div className="h-44">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={complianceBars}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                        <XAxis dataKey="role" tick={{ fontSize: 9 }} />
                        <YAxis domain={[0, 100]} tick={{ fontSize: 10 }} tickFormatter={(v: number) => `${v}%`} />
                        <Bar dataKey="pct" radius={[3, 3, 0, 0]}>
                          {complianceBars.map((entry) => (
                            <Cell
                              key={entry.role}
                              fill={entry.pct >= 80 ? '#16A34A' : entry.pct >= 50 ? '#D97706' : '#DC2626'}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
              {vioCats.length > 0 && (
                <div className="border border-slate-200 rounded p-3 bg-slate-50">
                  <div className="text-[11px] font-semibold text-slate-700 uppercase mb-2">
                    Violations by Category
                  </div>
                  <div className="h-44">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={vioCats}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                        <XAxis
                          dataKey="type"
                          tick={{ fontSize: 9 }}
                          tickFormatter={(v: string) =>
                            v.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())
                          }
                        />
                        <YAxis tick={{ fontSize: 10 }} allowDecimals={false} />
                        <Bar dataKey="count" fill="#DC2626" radius={[3, 3, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
