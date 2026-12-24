import { useEffect, useState } from 'react';
import { useOutletContext } from 'react-router-dom';
import { CheckCircle2, Crosshair, UserPlus, Users } from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { apiClient } from '../services/api';
import type {
  Camera,
  CameraDetail,
  Intersection,
  RetentionCleanupResponse,
  RetentionPolicyRead,
  UserRead,
} from '../types/traffic';

interface LayoutContext {
  intersections: Intersection[];
  cameras: Camera[];
}

export function CameraManagementPage() {
  const { hasRole } = useAuth();
  const isAdmin = hasRole('admin');
  const { intersections, cameras } = useOutletContext<LayoutContext>();
  const [selectedCamId, setSelectedCamId] = useState<number>(0);
  const [camDetail, setCamDetail] = useState<CameraDetail | null>(null);
  const [points, setPoints] = useState<number[][]>([]);
  const [widthM, setWidthM] = useState('3.5');
  const [lengthM, setLengthM] = useState('10.0');
  const [tolerance, setTolerance] = useState('5.0');
  const [calMsg, setCalMsg] = useState<string | null>(null);
  const [retention, setRetention] = useState<RetentionPolicyRead | null>(null);
  const [cleanupResult, setCleanupResult] = useState<RetentionCleanupResponse | null>(null);
  const [users, setUsers] = useState<UserRead[]>([]);
  const [newEmail, setNewEmail] = useState('');
  const [newName, setNewName] = useState('');
  const [newPass, setNewPass] = useState('');
  const [newRole, setNewRole] = useState('operator');
  const [userMsg, setUserMsg] = useState<string | null>(null);

  const loadUsers = () => {
    if (isAdmin) {
      apiClient.getUsers().then(setUsers).catch(() => {});
    }
  };

  useEffect(() => {
    apiClient.getRetentionPolicy().then(setRetention).catch(() => {});
    loadUsers();
  }, [isAdmin]);

  useEffect(() => {
    if (cameras.length > 0 && selectedCamId === 0) {
      setSelectedCamId(cameras[0].id);
    }
  }, [cameras, selectedCamId]);

  useEffect(() => {
    if (selectedCamId > 0) {
      apiClient.getCameraDetail(selectedCamId).then(setCamDetail).catch(() => {});
    }
  }, [selectedCamId]);

  const handleImageClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (points.length >= 4) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const w = camDetail?.resolution_width || 1280;
    const h = camDetail?.resolution_height || 720;
    const px = Math.round(((e.clientX - rect.left) / rect.width) * w);
    const py = Math.round(((e.clientY - rect.top) / rect.height) * h);
    setPoints((prev) => [...prev, [px, py]]);
  };

  const handleCalibrate = async () => {
    if (!camDetail || points.length !== 4) return;
    setCalMsg(null);
    const wM = Number(widthM) || 3.5;
    const lM = Number(lengthM) || 10.0;
    const groundPts = [
      [0, 0],
      [wM, 0],
      [wM, lM],
      [0, lM],
    ];
    try {
      const res = await apiClient.calibrateCamera(
        camDetail.id,
        points,
        groundPts,
        Number(tolerance) || 5.0
      );
      setCalMsg(
        `Calibrated! Reprojection error: ${res.homography_matrix.reprojection_error_m ?? 0} m`
      );
      const updated = await apiClient.getCameraDetail(camDetail.id);
      setCamDetail(updated);
    } catch (err) {
      setCalMsg(err instanceof Error ? err.message : 'Calibration failed.');
    }
  };

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-lg font-semibold text-slate-900">Camera &amp; Homography Calibration</h1>
        <p className="text-xs text-slate-500">
          Intersections, 4-point road-plane homography calibration, and speed tolerance settings
        </p>
      </div>

      <div className="bg-white border border-slate-200 rounded-md p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Crosshair className="h-4 w-4 text-slate-700" />
            <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide">
              4-Point Road-Plane Calibration
            </h2>
            {camDetail?.calibration?.is_calibrated && (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-medium bg-emerald-50 text-emerald-700 border border-emerald-200">
                <CheckCircle2 className="h-3 w-3" />
                Calibrated
              </span>
            )}
          </div>
          <select
            value={selectedCamId}
            onChange={(e) => {
              setSelectedCamId(Number(e.target.value));
              setPoints([]);
            }}
            className="border border-slate-200 rounded px-2.5 py-1 text-xs bg-white"
          >
            {cameras.map((c) => (
              <option key={c.id} value={c.id}>
                {c.camera_code} — {c.name}
              </option>
            ))}
          </select>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
          <label className="block">
            <span className="text-slate-600">Road Width (m)</span>
            <input
              type="number"
              step="0.1"
              value={widthM}
              onChange={(e) => setWidthM(e.target.value)}
              className="mt-1 w-full border border-slate-200 rounded px-2.5 py-1.5"
            />
          </label>
          <label className="block">
            <span className="text-slate-600">Zone Length (m)</span>
            <input
              type="number"
              step="0.5"
              value={lengthM}
              onChange={(e) => setLengthM(e.target.value)}
              className="mt-1 w-full border border-slate-200 rounded px-2.5 py-1.5"
            />
          </label>
          <label className="block">
            <span className="text-slate-600">Speed Tolerance (km/h)</span>
            <input
              type="number"
              step="1"
              value={tolerance}
              onChange={(e) => setTolerance(e.target.value)}
              className="mt-1 w-full border border-slate-200 rounded px-2.5 py-1.5"
            />
          </label>
        </div>

        <div
          onClick={handleImageClick}
          className="relative border border-slate-200 rounded bg-slate-900 cursor-crosshair overflow-hidden max-h-72 flex items-center justify-center"
        >
          {camDetail?.reference_snapshot_url ? (
            <img
              src={camDetail.reference_snapshot_url}
              alt="Camera Reference"
              className="w-full max-h-72 object-contain select-none"
            />
          ) : (
            <div className="py-16 text-xs text-slate-400">
              Click 4 road-plane corners here (or upload a video to load a reference snapshot)
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="font-mono text-slate-600">
            Selected Points ({points.length}/4): {JSON.stringify(points)}
          </div>
          <div className="space-x-2">
            <button
              onClick={() => setPoints([])}
              className="px-2.5 py-1.5 rounded border border-slate-200 text-slate-700 hover:bg-slate-50"
            >
              Reset Points
            </button>
            <button
              onClick={handleCalibrate}
              disabled={points.length !== 4 || !isAdmin}
              title={!isAdmin ? 'Admin role required' : 'Save & Validate Calibration'}
              className="px-3 py-1.5 rounded bg-slate-900 text-white disabled:opacity-40 hover:bg-slate-800"
            >
              Save &amp; Validate Calibration
            </button>
          </div>
        </div>
        {calMsg && <div className="text-xs text-emerald-700 font-medium">{calMsg}</div>}
      </div>

      <div className="bg-white border border-slate-200 rounded-md p-4">
        <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide mb-3">
          Intersections ({intersections.length})
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 text-slate-500">
              <tr>
                <th className="py-2 pr-4 font-medium">Code</th>
                <th className="py-2 pr-4 font-medium">Name</th>
                <th className="py-2 pr-4 font-medium">City</th>
                <th className="py-2 font-medium">Timezone</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {intersections.map((i) => (
                <tr key={i.id}>
                  <td className="py-2 pr-4 font-mono font-medium text-slate-900">{i.code}</td>
                  <td className="py-2 pr-4 text-slate-700">{i.name}</td>
                  <td className="py-2 pr-4 text-slate-600">{i.city}</td>
                  <td className="py-2 text-slate-600 font-mono">{i.timezone}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Admin-Only Data Retention & Cleanup Panel */}
      <div className="bg-white border border-slate-200 rounded-md p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-2">
          <div>
            <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide">
              Data Retention &amp; Privacy Controls
            </h2>
            <p className="text-[11px] text-slate-500">
              Raw video retention:{' '}
              <strong className="font-mono">{retention?.raw_video_days ?? 30} days</strong> |
              Unverified evidence:{' '}
              <strong className="font-mono">{retention?.evidence_days ?? 90} days</strong> (verified
              audit records preserved)
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={!isAdmin}
              title={!isAdmin ? 'Admin role required' : 'Preview expired objects (dry-run)'}
              onClick={() =>
                apiClient
                  .triggerRetentionCleanup({ dry_run: true })
                  .then(setCleanupResult)
                  .catch(() => {})
              }
              className="px-2.5 py-1.5 text-xs rounded border border-slate-200 text-slate-700 hover:bg-slate-50 disabled:opacity-40"
            >
              Dry-Run Cleanup
            </button>
            <button
              type="button"
              disabled={!isAdmin}
              title={!isAdmin ? 'Admin role required' : 'Purge expired raw videos & unverified evidence'}
              onClick={() =>
                apiClient
                  .triggerRetentionCleanup({ dry_run: false })
                  .then(setCleanupResult)
                  .catch(() => {})
              }
              className="px-3 py-1.5 text-xs rounded bg-red-600 text-white hover:bg-red-700 disabled:opacity-40"
            >
              Run Retention Purge
            </button>
          </div>
        </div>
        {cleanupResult && (
          <div className="text-xs font-mono text-slate-700 bg-slate-50 border border-slate-200 rounded p-2.5">
            {cleanupResult.dry_run ? '[DRY RUN] ' : '[PURGED] '}
            Videos: {cleanupResult.purged_videos} | Unverified Evidence: {cleanupResult.purged_evidence} | Preserved Verified: {cleanupResult.preserved_verified}
          </div>
        )}
      </div>

      {/* Admin-Only User & Role Access Management */}
      {isAdmin && (
        <div className="bg-white border border-slate-200 rounded-md p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-2">
            <div className="flex items-center gap-2">
              <Users className="h-4 w-4 text-slate-700" />
              <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide">
                User &amp; Role Access Management ({users.length})
              </h2>
            </div>
            {userMsg && <span className="text-xs text-emerald-700 font-medium">{userMsg}</span>}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              type="email"
              value={newEmail}
              onChange={(e) => setNewEmail(e.target.value)}
              placeholder="Email"
              className="px-2.5 py-1.5 text-xs border border-slate-200 rounded bg-slate-50 w-44"
            />
            <input
              type="text"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              placeholder="Full Name"
              className="px-2.5 py-1.5 text-xs border border-slate-200 rounded bg-slate-50 w-36"
            />
            <input
              type="password"
              value={newPass}
              onChange={(e) => setNewPass(e.target.value)}
              placeholder="Password (min 6)"
              className="px-2.5 py-1.5 text-xs border border-slate-200 rounded bg-slate-50 w-36"
            />
            <select
              value={newRole}
              onChange={(e) => setNewRole(e.target.value)}
              className="px-2 py-1.5 text-xs border border-slate-200 rounded bg-slate-50"
            >
              <option value="operator">Operator</option>
              <option value="reviewer">Reviewer</option>
              <option value="admin">Admin</option>
            </select>
            <button
              type="button"
              disabled={!newEmail.trim() || !newName.trim() || newPass.length < 6}
              onClick={() => {
                setUserMsg(null);
                apiClient
                  .createUser({
                    email: newEmail.trim(),
                    full_name: newName.trim(),
                    password: newPass,
                    role: newRole,
                  })
                  .then(() => {
                    setNewEmail('');
                    setNewName('');
                    setNewPass('');
                    setUserMsg('User created.');
                    loadUsers();
                  })
                  .catch((e) => setUserMsg(e instanceof Error ? e.message : 'Failed'));
              }}
              className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium rounded bg-slate-900 text-white hover:bg-slate-800 disabled:opacity-40"
            >
              <UserPlus className="h-3.5 w-3.5" />
              <span>Create User</span>
            </button>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 text-slate-500">
                <tr>
                  <th className="py-2 pr-3 font-medium">Name</th>
                  <th className="py-2 pr-3 font-medium">Email</th>
                  <th className="py-2 pr-3 font-medium">Role</th>
                  <th className="py-2 font-medium text-right">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {users.map((u) => (
                  <tr key={u.id}>
                    <td className="py-2 pr-3 font-medium text-slate-900">{u.full_name}</td>
                    <td className="py-2 pr-3 font-mono text-slate-600">{u.email}</td>
                    <td className="py-2 pr-3">
                      <select
                        value={u.role}
                        onChange={(e) =>
                          apiClient
                            .updateUser(u.id, { role: e.target.value })
                            .then(() => loadUsers())
                            .catch((err) =>
                              setUserMsg(err instanceof Error ? err.message : 'Update failed')
                            )
                        }
                        className="px-2 py-0.5 text-xs border border-slate-200 rounded bg-white"
                      >
                        <option value="admin">admin</option>
                        <option value="operator">operator</option>
                        <option value="reviewer">reviewer</option>
                      </select>
                    </td>
                    <td className="py-2 text-right">
                      <button
                        type="button"
                        onClick={() =>
                          apiClient
                            .updateUser(u.id, { is_active: !u.is_active })
                            .then(() => loadUsers())
                            .catch((err) =>
                              setUserMsg(err instanceof Error ? err.message : 'Update failed')
                            )
                        }
                        className={`px-2 py-0.5 rounded text-[11px] font-medium border ${
                          u.is_active
                            ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                            : 'bg-slate-100 text-slate-600 border-slate-300'
                        }`}
                      >
                        {u.is_active ? 'Active' : 'Inactive'}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
