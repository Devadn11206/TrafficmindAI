import { useCallback, useEffect, useRef, useState } from 'react';
import { Eye, Plus, ShieldAlert, Trash2, X } from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { apiClient } from '../services/api';
import type { VehicleTrack, VehicleTrackDetail, VideoRecord, WatchlistEntry } from '../types/traffic';

export function VehicleIntelligencePage() {
  const [tracks, setTracks] = useState<VehicleTrack[]>([]);
  const [videos, setVideos] = useState<VideoRecord[]>([]);
  const [search, setSearch] = useState('');
  const [videoId, setVideoId] = useState<string>('');
  const [vehicleClass, setVehicleClass] = useState<string>('');
  const [hasViolationsOnly, setHasViolationsOnly] = useState(false);
  const [plateStatus, setPlateStatus] = useState('');
  const [selectedTrack, setSelectedTrack] = useState<VehicleTrackDetail | null>(null);
  const dossierRef = useRef<HTMLDivElement | null>(null);

  const { hasRole } = useAuth();
  const canEditWatchlist = hasRole('admin', 'reviewer');
  const isAdmin = hasRole('admin');
  const [watchlist, setWatchlist] = useState<WatchlistEntry[]>([]);
  const [wlPlate, setWlPlate] = useState('');
  const [wlReason, setWlReason] = useState('Repeat Offender');
  const [wlSeverity, setWlSeverity] = useState('high');

  const loadWatchlist = useCallback(() => {
    apiClient.getWatchlist().then(setWatchlist).catch(() => {});
  }, []);

  useEffect(() => {
    apiClient.getVideos().then((res) => setVideos(res.items)).catch(() => {});
    loadWatchlist();
  }, [loadWatchlist]);

  const loadTracks = useCallback(async () => {
    try {
      const res = await apiClient.getTracks({
        videoId: videoId ? Number(videoId) : undefined,
        vehicleClass: vehicleClass || undefined,
        hasViolations: hasViolationsOnly ? true : undefined,
        plateStatus: plateStatus || undefined,
        search: search || undefined,
        limit: 100,
      });
      setTracks(res.items);
    } catch {
      // ignore
    }
  }, [videoId, vehicleClass, hasViolationsOnly, plateStatus, search]);

  useEffect(() => {
    loadTracks();
  }, [loadTracks]);

  const handleSelectTrack = async (id: number) => {
    try {
      const detail = await apiClient.getTrackDetail(id);
      setSelectedTrack(detail);
      setTimeout(() => {
        dossierRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 50);
    } catch {
      // ignore
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-slate-900">Vehicle Intelligence</h1>
          <p className="text-xs text-slate-500">
            Unified vehicle profiles binding plates, occupants, calibrated speeds, and violations
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <input
            type="text"
            placeholder="Search VEH_001 or TN01AB1234..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="border border-slate-200 rounded px-3 py-1.5 text-xs bg-white text-slate-800 w-56"
          />
          <select
            value={videoId}
            onChange={(e) => setVideoId(e.target.value)}
            className="border border-slate-200 rounded px-2.5 py-1.5 text-xs bg-white text-slate-700"
          >
            <option value="">All Videos</option>
            {videos.map((v) => (
              <option key={v.id} value={v.id}>
                {v.filename}
              </option>
            ))}
          </select>
          <select
            value={vehicleClass}
            onChange={(e) => setVehicleClass(e.target.value)}
            className="border border-slate-200 rounded px-2.5 py-1.5 text-xs bg-white text-slate-700"
          >
            <option value="">All Classes</option>
            <option value="car">Car</option>
            <option value="motorcycle">Motorcycle</option>
            <option value="bus">Bus</option>
            <option value="truck">Truck</option>
            <option value="auto_rickshaw">Auto Rickshaw</option>
          </select>
          <select
            value={plateStatus}
            onChange={(e) => setPlateStatus(e.target.value)}
            className="border border-slate-200 rounded px-2.5 py-1.5 text-xs bg-white text-slate-700"
          >
            <option value="">All Plates</option>
            <option value="recognized">Recognized</option>
            <option value="partial">Partial</option>
            <option value="unreadable">Unreadable</option>
          </select>
          <label className="inline-flex items-center gap-1.5 text-xs text-slate-700 border border-slate-200 rounded px-2.5 py-1.5 bg-white cursor-pointer">
            <input
              type="checkbox"
              checked={hasViolationsOnly}
              onChange={(e) => setHasViolationsOnly(e.target.checked)}
            />
            <span>Violations Only</span>
          </label>
        </div>
      </div>

      <div className="bg-white border border-slate-200 rounded-md p-4">
        <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide mb-3">
          Tracked Vehicles ({tracks.length})
        </h2>
        {tracks.length === 0 ? (
          <div className="text-xs text-slate-500 py-8 text-center">
            No vehicle tracks found. Run the AI pipeline on a video in Live Monitoring.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 text-slate-500">
                <tr>
                  <th className="py-2 pr-3 font-medium">Track ID</th>
                  <th className="py-2 pr-3 font-medium">Type</th>
                  <th className="py-2 pr-3 font-medium">Registration</th>
                  <th className="py-2 pr-3 font-medium">Occupants</th>
                  <th className="py-2 pr-3 font-medium">Speed</th>
                  <th className="py-2 pr-3 font-medium">Violations</th>
                  <th className="py-2 text-right font-medium">Dossier</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {tracks.map((t) => (
                  <tr key={t.id} className="hover:bg-slate-50">
                    <td className="py-2 pr-3 font-mono font-semibold text-slate-900">
                      {t.track_code}
                    </td>
                    <td className="py-2 pr-3 capitalize text-slate-700">
                      {t.vehicle_class.replace(/_/g, ' ')}
                    </td>
                    <td className="py-2 pr-3 font-mono">
                      {t.registration_number ? (
                        <span className="px-1.5 py-0.5 rounded bg-slate-100 border border-slate-200 text-slate-800">
                          {t.registration_number}
                        </span>
                      ) : (
                        <span className="text-slate-400">Unreadable</span>
                      )}
                    </td>
                    <td className="py-2 pr-3">
                      {t.occupants_summary ? (
                        <div className="flex flex-wrap gap-1">
                          {t.occupants_summary.split(',').map((part, idx) => {
                            const txt = part.trim();
                            const isNotWorn = txt.includes('not_worn');
                            const isWorn = txt.includes('worn') && !isNotWorn;
                            return (
                              <span
                                key={idx}
                                className={`inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-medium capitalize border ${
                                  isNotWorn
                                    ? 'bg-red-50 text-red-700 border-red-200'
                                    : isWorn
                                    ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                                    : 'bg-slate-100 text-slate-600 border-slate-200'
                                }`}
                              >
                                {txt.replace(/_/g, ' ')}
                              </span>
                            );
                          })}
                        </div>
                      ) : (
                        <span className="text-slate-400">—</span>
                      )}
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-600">
                      {t.estimated_speed_kmph !== null ? `${t.estimated_speed_kmph} km/h` : '—'}
                    </td>
                    <td className="py-2 pr-3">
                      {t.violations_count && t.violations_count > 0 ? (
                        <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-red-50 text-red-700 border border-red-200">
                          {t.violations_count}
                        </span>
                      ) : (
                        <span className="text-slate-400">0</span>
                      )}
                    </td>
                    <td className="py-2 text-right">
                      <button
                        onClick={() => handleSelectTrack(t.id)}
                        className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-200 text-slate-700 hover:bg-slate-100"
                      >
                        <Eye className="h-3 w-3" />
                        <span>Inspect</span>
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {selectedTrack && (
        <div ref={dossierRef} className="bg-white border border-slate-200 rounded-md p-4 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-200 pb-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Vehicle Intelligence Dossier — {selectedTrack.track_code} ({selectedTrack.vehicle_class})
              </h3>
              <p className="text-[11px] text-slate-500 font-mono">
                Camera: {selectedTrack.camera_code || 'CAM'} | Plate:{' '}
                {selectedTrack.registration_number || 'Unreadable'} | Speed:{' '}
                {selectedTrack.estimated_speed_kmph !== null
                  ? `${selectedTrack.estimated_speed_kmph} km/h`
                  : 'Uncalibrated'}
              </p>
            </div>
            <button
              onClick={() => setSelectedTrack(null)}
              className="p-1 rounded hover:bg-slate-100 text-slate-500"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="border border-slate-200 rounded p-3 bg-slate-50">
              <div className="text-xs font-semibold text-slate-800 mb-2">Trajectory Path</div>
              <svg viewBox="0 0 1280 720" className="w-full h-36 bg-white border border-slate-200 rounded">
                {selectedTrack.trajectory_summary?.points &&
                  selectedTrack.trajectory_summary.points.length >= 2 && (
                    <polyline
                      fill="none"
                      stroke="#0f172a"
                      strokeWidth="6"
                      points={selectedTrack.trajectory_summary.points
                        .map((p) => `${p[0]},${p[1]}`)
                        .join(' ')}
                    />
                  )}
              </svg>
            </div>

            <div className="border border-slate-200 rounded p-3 bg-slate-50">
              <div className="text-xs font-semibold text-slate-800 mb-2">Number Plate Crop</div>
              {selectedTrack.plate_crop_url ? (
                <img
                  src={selectedTrack.plate_crop_url}
                  alt="Plate Crop"
                  className="w-full h-36 object-contain bg-white border border-slate-200 rounded"
                />
              ) : (
                <div className="h-36 flex items-center justify-center text-xs text-slate-400 bg-white border border-slate-200 rounded">
                  No plate crop captured
                </div>
              )}
            </div>

            <div className="border border-slate-200 rounded p-3 space-y-2">
              <div className="text-xs font-semibold text-slate-800">
                Occupants ({selectedTrack.occupants?.length || 0}) &amp; Violations (
                {selectedTrack.violations?.length || 0})
              </div>
              <div className="space-y-1.5 text-xs">
                {(selectedTrack.occupants || []).map((o) => (
                  <div key={o.id} className="p-2 rounded bg-slate-50 border border-slate-200 flex justify-between">
                    <span className="font-medium capitalize">
                      {o.occupant_code} ({o.role.replace(/_/g, ' ')})
                    </span>
                    <span className="font-mono text-slate-700">
                      {o.helmet_status !== 'not_applicable'
                        ? `Helmet: ${o.helmet_status}`
                        : `Belt: ${o.seatbelt_status}`}
                    </span>
                  </div>
                ))}
                {(selectedTrack.violations || []).map((v) => (
                  <div key={v.id} className="p-2 rounded bg-red-50 border border-red-200 text-red-700 flex justify-between">
                    <span className="font-mono font-semibold">{v.violation_code}</span>
                    <span className="capitalize">{v.violation_type.replace(/_/g, ' ')}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {selectedTrack.historical_observations && selectedTrack.historical_observations.length > 0 && (
            <div className="border border-slate-200 rounded p-3">
              <div className="text-xs font-semibold text-slate-800 mb-1">
                Historical Observations (Unverified Cross-Camera Matches)
              </div>
              <div className="text-[11px] text-slate-500 mb-2">
                Matches share the same normalized plate text and are marked unverified unless manually confirmed.
              </div>
              <div className="space-y-1 text-xs font-mono">
                {selectedTrack.historical_observations.map((h) => (
                  <div key={h.track_id} className="flex justify-between border-t border-slate-100 pt-1">
                    <span>
                      {h.track_code} (Video #{h.video_id}, Cam #{h.camera_id})
                    </span>
                    <span>{h.created_at}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Plate Watchlist / BOLO Manager */}
      <div className="bg-white border border-slate-200 rounded-md p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-2">
          <div className="flex items-center gap-2">
            <ShieldAlert className="h-4 w-4 text-red-600" />
            <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide">
              Plate Watchlist / BOLO Manager ({watchlist.length})
            </h2>
          </div>
          {canEditWatchlist && (
            <div className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                value={wlPlate}
                onChange={(e) => setWlPlate(e.target.value.toUpperCase())}
                placeholder="Plate (e.g. TN01AB1234)"
                className="px-2.5 py-1 text-xs font-mono border border-slate-200 rounded bg-slate-50 w-40"
              />
              <input
                type="text"
                value={wlReason}
                onChange={(e) => setWlReason(e.target.value)}
                placeholder="Reason"
                className="px-2.5 py-1 text-xs border border-slate-200 rounded bg-slate-50 w-40"
              />
              <select
                value={wlSeverity}
                onChange={(e) => setWlSeverity(e.target.value)}
                className="px-2 py-1 text-xs border border-slate-200 rounded bg-slate-50"
              >
                <option value="high">High</option>
                <option value="critical">Critical</option>
              </select>
              <button
                type="button"
                disabled={!wlPlate.trim()}
                onClick={() => {
                  apiClient
                    .addWatchlistEntry({
                      plate_number: wlPlate.trim(),
                      reason: wlReason.trim() || 'Watchlist',
                      severity: wlSeverity,
                    })
                    .then(() => {
                      setWlPlate('');
                      loadWatchlist();
                    })
                    .catch(() => {});
                }}
                className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded bg-red-600 text-white hover:bg-red-700 disabled:opacity-40"
              >
                <Plus className="h-3 w-3" />
                <span>Add BOLO</span>
              </button>
            </div>
          )}
        </div>

        {watchlist.length === 0 ? (
          <p className="text-xs text-slate-400">No plates registered on the active watchlist.</p>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
            {watchlist.map((w) => (
              <div
                key={w.id}
                className="border border-red-200 bg-red-50/40 rounded px-3 py-2 flex items-center justify-between text-xs"
              >
                <div>
                  <div className="font-mono font-semibold text-slate-900">{w.plate_number}</div>
                  <div className="text-[11px] text-slate-600">
                    {w.reason} · <span className="uppercase font-semibold text-red-700">{w.severity}</span>
                  </div>
                </div>
                {isAdmin && (
                  <button
                    type="button"
                    onClick={() => apiClient.deleteWatchlistEntry(w.id).then(loadWatchlist).catch(() => {})}
                    className="p-1 text-slate-400 hover:text-red-600"
                    title="Remove from watchlist"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
