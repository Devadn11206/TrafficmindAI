import { useEffect, useState } from 'react';
import { Link, useOutletContext } from 'react-router-dom';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Eye } from 'lucide-react';
import { EmptyState } from '../components/common/EmptyState';
import { SkeletonCard, SkeletonKpiRow } from '../components/common/SkeletonCard';
import { useAuth } from '../context/AuthContext';
import { useGlobalFilters } from '../context/FilterContext';
import { apiClient } from '../services/api';
import type {
  Camera,
  OverviewAnalytics,
  TrafficAnalytics,
  VehicleCountAnalytics,
  ViolationAnalytics,
  ViolationRead,
} from '../types/traffic';

interface LayoutContext {
  cameras: Camera[];
}

const PIE_COLORS = ['#2563EB', '#16A34A', '#D97706', '#DC2626', '#7C3AED', '#0891B2', '#64748B'];

export function OverviewPage() {
  const { user } = useAuth();
  const role = user?.role ?? 'admin';
  const { cameras } = useOutletContext<LayoutContext>();
  const { filters } = useGlobalFilters();

  const camId = filters.cameraId ? Number(filters.cameraId) : undefined;
  const intId = filters.intersectionId ? Number(filters.intersectionId) : undefined;

  const [loading, setLoading] = useState(true);
  const [overview, setOverview] = useState<OverviewAnalytics | null>(null);
  const [vehicles, setVehicles] = useState<VehicleCountAnalytics | null>(null);
  const [vioStats, setVioStats] = useState<ViolationAnalytics | null>(null);
  const [traffic, setTraffic] = useState<TrafficAnalytics | null>(null);
  const [recentViolations, setRecentViolations] = useState<ViolationRead[]>([]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    Promise.all([
      apiClient.getOverviewAnalytics(camId, intId),
      apiClient.getVehicleAnalytics(undefined, camId, intId),
      apiClient.getViolationAnalytics({
        cameraId: camId,
        intersectionId: intId,
        dateFrom: filters.dateFrom || undefined,
        dateTo: filters.dateTo || undefined,
      }),
      apiClient.getTrafficAnalytics(camId, intId),
      apiClient.getViolations({ cameraId: camId, limit: 8 }),
    ])
      .then(([ov, veh, vs, tr, rv]) => {
        if (!active) return;
        setOverview(ov);
        setVehicles(veh);
        setVioStats(vs);
        setTraffic(tr);
        setRecentViolations(rv.items);
      })
      .catch(() => {})
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [camId, intId, filters.dateFrom, filters.dateTo]);

  const classData = Object.entries(vehicles?.by_class ?? {}).map(([name, value]) => ({
    name: name.replace(/_/g, ' '),
    value,
  }));

  const violationCatData = Object.entries(vioStats?.by_type ?? {}).map(([name, count]) => ({
    name: name.replace(/_/g, ' '),
    count,
  }));

  const volumeData = traffic?.hourly_volume ?? [];
  const visibleCameras = camId
    ? cameras.filter((c) => c.id === camId)
    : intId
      ? cameras.filter((c) => c.intersection_id === intId)
      : cameras;
  const onlineCount = visibleCameras.filter((c) => c.operational_status === 'online').length;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-slate-900">
            {role === 'operator'
              ? 'Traffic Operations Overview'
              : role === 'reviewer'
                ? 'Enforcement Audit Summary'
                : 'Command Center Overview'}
          </h1>
          <p className="text-xs text-slate-500">
            {role === 'operator'
              ? 'Live camera streams, media ingestion throughput, and operational health'
              : role === 'reviewer'
                ? 'Pending review queue, verified vs. rejected enforcement audit metrics'
                : 'Real-time intersection telemetry, compliance metrics, and pending review queue'}
          </p>
        </div>
        {role === 'reviewer' && (
          <Link
            to="/evidence"
            className="px-3 py-1.5 rounded bg-emerald-600 text-white text-xs font-medium hover:bg-emerald-700"
          >
            Start Reviewing Next Pending Incident →
          </Link>
        )}
        {role === 'operator' && (
          <Link
            to="/monitoring"
            className="px-3 py-1.5 rounded bg-blue-600 text-white text-xs font-medium hover:bg-blue-700"
          >
            Open Live Monitoring &amp; Upload →
          </Link>
        )}
        {role === 'admin' && (
          <Link
            to="/cameras"
            className="px-3 py-1.5 rounded border border-slate-200 bg-white text-slate-700 text-xs font-medium hover:bg-slate-50"
          >
            Cameras, Users &amp; Retention →
          </Link>
        )}
      </div>

      {/* 7 KPI Summary Cards */}
      {loading ? (
        <SkeletonKpiRow count={7} />
      ) : (
        <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-7 gap-3">
          <div className="bg-white border border-slate-200 rounded-md p-3.5">
            <div className="text-[11px] font-medium text-slate-500 uppercase">Total Vehicles</div>
            <div className="text-2xl font-semibold text-slate-900 tabular-nums mt-1">
              {overview?.total_vehicles ?? 0}
            </div>
            <div className="text-[11px] text-blue-600 tabular-nums mt-0.5">
              {overview?.total_counted_crossings ?? 0} line crossings
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-3.5">
            <div className="text-[11px] font-medium text-slate-500 uppercase">Total Violations</div>
            <div className="text-2xl font-semibold text-slate-900 tabular-nums mt-1">
              {overview?.total_violations ?? 0}
            </div>
            <div className="text-[11px] text-slate-600 tabular-nums mt-0.5">
              <span className="text-amber-600">{overview?.potential_violations ?? 0} pending</span>
              {' · '}
              <span className="text-emerald-600">{overview?.verified_violations ?? 0} verified</span>
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-3.5">
            <div className="text-[11px] font-medium text-slate-500 uppercase">Helmet Compliance</div>
            <div
              className={`text-2xl font-semibold tabular-nums mt-1 ${
                overview?.helmet_compliance_pct === null || overview?.helmet_compliance_pct === undefined
                  ? 'text-slate-400'
                  : overview.helmet_compliance_pct >= 80
                  ? 'text-emerald-600'
                  : overview.helmet_compliance_pct >= 50
                  ? 'text-amber-600'
                  : 'text-red-600'
              }`}
            >
              {overview?.helmet_compliance_pct !== null && overview?.helmet_compliance_pct !== undefined
                ? `${overview.helmet_compliance_pct}%`
                : 'N/A'}
            </div>
            <div className="text-[11px] text-slate-500 mt-0.5">Excludes uncertain</div>
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-3.5">
            <div className="text-[11px] font-medium text-slate-500 uppercase">Seatbelt Compliance</div>
            <div
              className={`text-2xl font-semibold tabular-nums mt-1 ${
                overview?.seatbelt_compliance_pct === null || overview?.seatbelt_compliance_pct === undefined
                  ? 'text-slate-400'
                  : overview.seatbelt_compliance_pct >= 80
                  ? 'text-emerald-600'
                  : overview.seatbelt_compliance_pct >= 50
                  ? 'text-amber-600'
                  : 'text-red-600'
              }`}
            >
              {overview?.seatbelt_compliance_pct !== null &&
              overview?.seatbelt_compliance_pct !== undefined
                ? `${overview.seatbelt_compliance_pct}%`
                : 'N/A'}
            </div>
            <div className="text-[11px] text-slate-500 mt-0.5">Excludes uncertain</div>
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-3.5">
            <div className="text-[11px] font-medium text-slate-500 uppercase">Overspeeding</div>
            <div className="text-2xl font-semibold text-red-600 tabular-nums mt-1">
              {overview?.overspeeding_events ?? 0}
            </div>
            <div className="text-[11px] text-slate-500 mt-0.5">Calibrated alerts</div>
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-3.5">
            <div className="text-[11px] font-medium text-slate-500 uppercase">Active Cameras</div>
            <div className="text-2xl font-semibold text-slate-900 tabular-nums mt-1">
              {onlineCount} / {visibleCameras.length}
            </div>
            <div className="text-[11px] text-emerald-600 mt-0.5">Operational</div>
          </div>

          <Link
            to="/violations?review_status=pending"
            className="bg-white border border-amber-200 rounded-md p-3.5 hover:bg-amber-50/40 transition-colors block"
          >
            <div className="text-[11px] font-medium text-amber-700 uppercase">Pending Review</div>
            <div className="text-2xl font-semibold text-amber-600 tabular-nums mt-1">
              {overview?.potential_violations ?? 0}
            </div>
            <div className="text-[11px] text-amber-700 mt-0.5 underline">Open review queue →</div>
          </Link>
        </div>
      )}

      {/* Primary Charts Grid */}
      {loading ? (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <SkeletonCard rows={5} />
          <SkeletonCard rows={5} />
          <SkeletonCard rows={5} />
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {/* Traffic Volume Over Time */}
          <div className="bg-white border border-slate-200 rounded-md p-4">
            <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide mb-3">
              Traffic Volume Over Time
            </h2>
            {volumeData.length === 0 ? (
              <EmptyState
                title="No traffic volume yet"
                description="Upload and process a traffic video in Live Monitoring to populate hourly volume."
              />
            ) : volumeData.length === 1 ? (
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={volumeData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="hour" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} allowDecimals={false} />
                    <Tooltip />
                    <Bar dataKey="volume" fill="#2563EB" radius={[4, 4, 0, 0]} maxBarSize={56} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={volumeData}>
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

          {/* Violations by Category */}
          <div className="bg-white border border-slate-200 rounded-md p-4">
            <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide mb-3">
              Violations by Category
            </h2>
            {violationCatData.length === 0 ? (
              <EmptyState
                title="No violations recorded"
                description="Detected violation candidates will appear here grouped by category."
              />
            ) : (
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={violationCatData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis
                      dataKey="name"
                      tick={{ fontSize: 10 }}
                      tickFormatter={(v: string) =>
                        v.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())
                      }
                    />
                    <YAxis tick={{ fontSize: 11 }} allowDecimals={false} />
                    <Tooltip />
                    <Bar dataKey="count" fill="#DC2626" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          {/* Vehicle Classification Distribution */}
          <div className="bg-white border border-slate-200 rounded-md p-4">
            <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide mb-3">
              Vehicle Classification Distribution
            </h2>
            {classData.length === 0 ? (
              <EmptyState
                title="No counted vehicles"
                description="Run the pipeline on a video in Live Monitoring to generate vehicle counts."
              />
            ) : (
              <div className="grid grid-cols-2 gap-2 items-center h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={classData}
                      dataKey="value"
                      nameKey="name"
                      innerRadius={38}
                      outerRadius={66}
                    >
                      {classData.map((entry, idx) => (
                        <Cell key={entry.name} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                      ))}
                    </Pie>
                    <Tooltip />
                  </PieChart>
                </ResponsiveContainer>
                <div className="space-y-1.5 text-xs overflow-y-auto max-h-48">
                  {classData.map((item, idx) => (
                    <div key={item.name} className="flex items-center justify-between gap-2">
                      <span className="flex items-center gap-1.5 capitalize text-slate-700">
                        <span
                          className="h-2.5 w-2.5 rounded-sm shrink-0"
                          style={{ backgroundColor: PIE_COLORS[idx % PIE_COLORS.length] }}
                        />
                        {item.name}
                      </span>
                      <span className="font-mono font-semibold tabular-nums text-slate-900">
                        {item.value}{' '}
                        <span className="text-[10px] font-normal text-slate-500">
                          ({Math.round((item.value / Math.max(1, classData.reduce((s, c) => s + c.value, 0))) * 100)}%)
                        </span>
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Camera Status Panel & Recent Potential Violations Table */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-4 bg-white border border-slate-200 rounded-md p-4">
          <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide mb-3">
            Camera Status ({visibleCameras.length})
          </h2>
          {visibleCameras.length === 0 ? (
            <EmptyState
              title="No cameras configured"
              description="Register cameras in Camera & Lane Config."
            />
          ) : (
            <div className="space-y-2">
              {visibleCameras.map((cam) => (
                <div
                  key={cam.id}
                  className="border border-slate-200 rounded px-3 py-2 flex items-center justify-between text-xs"
                >
                  <div>
                    <div className="font-mono font-semibold text-slate-900">{cam.camera_code}</div>
                    <div className="text-[11px] text-slate-500">{cam.name}</div>
                  </div>
                  <span
                    className={`px-2 py-0.5 rounded-full text-[10px] font-medium capitalize border ${
                      cam.operational_status === 'online'
                        ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                        : 'bg-red-50 text-red-700 border-red-200'
                    }`}
                  >
                    {cam.operational_status}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="lg:col-span-8 bg-white border border-slate-200 rounded-md p-4">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide">
              Recent Potential Violations
            </h2>
            <Link to="/violations" className="text-xs text-blue-600 hover:underline">
              View all →
            </Link>
          </div>
          {recentViolations.length === 0 ? (
            <EmptyState
              title="No violations recorded"
              description="Potential violations detected by the AI pipeline will appear here for human review."
            />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 text-slate-500">
                  <tr>
                    <th className="py-2 pr-3 font-medium">Code</th>
                    <th className="py-2 pr-3 font-medium">Type</th>
                    <th className="py-2 pr-3 font-medium">Plate</th>
                    <th className="py-2 pr-3 font-medium">Conf</th>
                    <th className="py-2 pr-3 font-medium">Status</th>
                    <th className="py-2 text-right font-medium">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {recentViolations.map((v) => (
                    <tr key={v.id} className="hover:bg-slate-50">
                      <td className="py-2 pr-3 font-mono font-medium text-slate-900">
                        {v.violation_code}
                      </td>
                      <td className="py-2 pr-3 capitalize text-slate-700">
                        {v.violation_type.replace(/_/g, ' ')}
                      </td>
                      <td className="py-2 pr-3 font-mono text-slate-700">
                        {v.registration_number || <span className="text-slate-400">Unreadable</span>}
                      </td>
                      <td className="py-2 pr-3 font-mono tabular-nums text-slate-600">
                        {(v.confidence * 100).toFixed(1)}%
                      </td>
                      <td className="py-2 pr-3">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-medium border capitalize ${
                            v.review_status === 'verified' || v.review_status === 'approved'
                              ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                              : v.review_status === 'rejected'
                                ? 'bg-red-50 text-red-700 border-red-200'
                                : 'bg-amber-50 text-amber-700 border-amber-200'
                          }`}
                        >
                          {v.review_status.replace(/_/g, ' ')}
                        </span>
                      </td>
                      <td className="py-2 text-right">
                        <Link
                          to={`/evidence?violation_id=${v.id}`}
                          className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-200 text-slate-700 hover:bg-slate-100"
                        >
                          <Eye className="h-3 w-3" />
                          <span>Inspect Evidence</span>
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
