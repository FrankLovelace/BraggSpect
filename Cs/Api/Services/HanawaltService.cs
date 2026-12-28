using Microsoft.Data.Sqlite;
using MySqlConnector;
using Api.Models;
using System.Net.Http.Json;
using System.Text.Json.Serialization;
using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using System.Linq;
using System.IO;

namespace Api.Services
{
    public class HanawaltService
    {
        private static readonly Dictionary<string, double> AnodeWavelengths = new(StringComparer.OrdinalIgnoreCase)
        {
            ["Cu"] = 1.54060,
            ["Mo"] = 0.70930,
            ["Co"] = 1.78896,
            ["Cr"] = 2.28970,
            ["Fe"] = 1.93604,
            ["W"] = 0.20901
        };

        private static readonly double[] BucketWeights = { 3.0, 2.5, 2.0, 1.5, 1.2, 1.0, 1.0, 1.0 };

        private readonly HttpClient _httpClient;
        private readonly string _sqliteConn;
        private readonly string _pythonBaseUrl;
        private readonly string _mysqlConn = "Server=sql.crystallography.net;Port=3306;Database=cod;Uid=cod_reader;Pwd=;";

        public HanawaltService()
        {
            _httpClient = new HttpClient { Timeout = TimeSpan.FromMinutes(5) };
            _pythonBaseUrl = (Environment.GetEnvironmentVariable("PYTHON_ENGINE_URL") ?? "http://localhost:8000").TrimEnd('/');
            string dbPath = ResolveDbPath();
            _sqliteConn = $"Data Source={dbPath};Mode=ReadOnly";
        }

        private static string ResolveDbPath()
        {
            string? envPath = Environment.GetEnvironmentVariable("HANAWALT_DB_PATH");
            if (!string.IsNullOrWhiteSpace(envPath)) return envPath;

            foreach (string start in new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory })
            {
                var dir = new DirectoryInfo(start);
                for (int i = 0; i < 6 && dir != null; i++)
                {
                    string candidate = Path.Combine(dir.FullName, "bd", "HanawaltIndex.db");
                    if (File.Exists(candidate)) return candidate;
                    dir = dir.Parent;
                }
            }

            return Path.Combine(AppContext.BaseDirectory, "HanawaltIndex.db");
        }

        public async Task<List<CodResult>> PipelineSearchAsync(List<double> dValues, double[] xExp, double[] yExp, string anode)
        {
            var finalResults = new List<CodResult>();
            if (dValues == null || dValues.Count == 0) return finalResults;

            var rawIds = await GetRawIdsFromSqlite(dValues, anode);
            if (rawIds.Count == 0) return finalResults;

            var pythonPayload = new
            {
                ids = rawIds,
                x = xExp,
                y = yExp,
                anode = anode
            };

            var pyResponse = await _httpClient.PostAsJsonAsync($"{_pythonBaseUrl}/api/math/pipeline-score", pythonPayload);
            if (!pyResponse.IsSuccessStatusCode)
            {
                var detail = await pyResponse.Content.ReadAsStringAsync();
                throw new Exception($"El motor Python falló ({(int)pyResponse.StatusCode}): {detail}");
            }

            var pyResult = await pyResponse.Content.ReadFromJsonAsync<ScoredResponse>();
            if (pyResult == null || pyResult.Candidates.Count == 0) return finalResults;

            finalResults = await EnrichWithMetadata(pyResult.Candidates);

            return finalResults;
        }

        private async Task<List<int>> GetRawIdsFromSqlite(List<double> dValues, string anode)
        {
            var ids = new List<int>();
            double wl = AnodeWavelengths.TryGetValue(anode ?? "Cu", out double foundWl) ? foundWl : 1.54060;
            const double deltaTwoTheta = 0.40;

            var buckets = new List<(double DMin, double DMax, double Weight)>();
            foreach (double d in dValues)
            {
                if (buckets.Count >= BucketWeights.Length) break;
                if (d <= 0) continue;

                double sinTheta = wl / (2.0 * d);
                if (sinTheta <= 0.0 || sinTheta >= 1.0) continue;

                double twoTheta = Math.Asin(sinTheta) * (360.0 / Math.PI);
                double tthLo = Math.Max(1.0, twoTheta - deltaTwoTheta);
                double tthHi = Math.Min(179.0, twoTheta + deltaTwoTheta);

                double dMin = wl / (2.0 * Math.Sin(tthHi * Math.PI / 360.0));
                double dMax = wl / (2.0 * Math.Sin(tthLo * Math.PI / 360.0));
                buckets.Add((dMin, dMax, BucketWeights[buckets.Count]));
            }

            if (buckets.Count == 0) return ids;

            var whereClauses = new List<string>(buckets.Count);
            var scoreClauses = new List<string>(buckets.Count);
            var hitClauses = new List<string>(buckets.Count);

            using var conn = new SqliteConnection(_sqliteConn);
            await conn.OpenAsync();
            var cmd = conn.CreateCommand();

            for (int i = 0; i < buckets.Count; i++)
            {
                string minParam = $"@min{i}";
                string maxParam = $"@max{i}";
                string weightParam = $"@w{i}";

                whereClauses.Add($"(d_spacing BETWEEN {minParam} AND {maxParam})");
                scoreClauses.Add($"MAX(CASE WHEN d_spacing BETWEEN {minParam} AND {maxParam} THEN {weightParam} ELSE 0 END)");
                hitClauses.Add($"MAX(CASE WHEN d_spacing BETWEEN {minParam} AND {maxParam} THEN 1 ELSE 0 END)");

                cmd.Parameters.AddWithValue(minParam, buckets[i].DMin);
                cmd.Parameters.AddWithValue(maxParam, buckets[i].DMax);
                cmd.Parameters.AddWithValue(weightParam, buckets[i].Weight);
            }

            int minHits = Math.Min(2, buckets.Count);
            cmd.Parameters.AddWithValue("@min_hits", minHits);

            cmd.CommandText = $@"
                SELECT cod_id,
                       ({string.Join(" + ", scoreClauses)}) AS wscore,
                       ({string.Join(" + ", hitClauses)}) AS distinct_hits
                FROM hanawalt_peaks
                WHERE rank <= 5 AND ({string.Join(" OR ", whereClauses)})
                GROUP BY cod_id
                HAVING distinct_hits >= @min_hits
                ORDER BY distinct_hits DESC, wscore DESC
                LIMIT 800";

            using var reader = await cmd.ExecuteReaderAsync();
            while (reader.Read())
            {
                ids.Add(reader.GetInt32(0));
            }

            return ids;
        }

        private async Task<List<CodResult>> EnrichWithMetadata(List<PythonCandidate> pyCandidates)
        {
            var enrichedList = new List<CodResult>();
            if (pyCandidates == null || pyCandidates.Count == 0) return enrichedList;

            var byId = pyCandidates.ToDictionary(c => c.Id);

            using var conn = new MySqlConnection(_mysqlConn);
            await conn.OpenAsync();

            string ids = string.Join(",", byId.Keys);
            string sql = $@"SELECT file, formula, commonname, chemname, sg, a, b, c, alpha, beta, gamma
                            FROM data WHERE file IN ({ids})";

            using var cmd = new MySqlCommand(sql, conn);
            using var reader = await cmd.ExecuteReaderAsync();

            while (reader.Read())
            {
                int id = reader.GetInt32(0);
                byId.TryGetValue(id, out var pyData);

                enrichedList.Add(new CodResult
                {
                    Id = id,
                    MatchScore = pyData?.MatchScore ?? 0,
                    TheorPrecision = pyData?.TheorPrecision,
                    ExpRecall = pyData?.ExpRecall,
                    ClusterSize = pyData?.ClusterSize ?? 1,
                    VariantIds = pyData?.VariantIds ?? new List<int>(),
                    Formula = reader.IsDBNull(1) ? "N/A" : reader.GetString(1),
                    Name = !reader.IsDBNull(2) ? reader.GetString(2) : (!reader.IsDBNull(3) ? reader.GetString(3) : "Fase Desconocida"),
                    SpaceGroup = reader.IsDBNull(4) ? "" : reader.GetString(4),
                    A = reader.IsDBNull(5) ? 0 : reader.GetDouble(5),
                    B = reader.IsDBNull(6) ? 0 : reader.GetDouble(6),
                    C = reader.IsDBNull(7) ? 0 : reader.GetDouble(7),
                    Alpha = reader.IsDBNull(8) ? 90 : reader.GetDouble(8),
                    Beta = reader.IsDBNull(9) ? 90 : reader.GetDouble(9),
                    Gamma = reader.IsDBNull(10) ? 90 : reader.GetDouble(10),
                    TheoreticalPeaks = pyData?.TheoreticalPeaks ?? new List<PeakData>()
                });
            }

            return enrichedList.OrderByDescending(x => x.MatchScore).ToList();
        }

        private class ScoredResponse
        {
            public List<PythonCandidate> Candidates { get; set; } = new();
        }

        private class PythonCandidate
        {
            [JsonPropertyName("id")]
            public int Id { get; set; }

            [JsonPropertyName("match_score")]
            public double MatchScore { get; set; }

            [JsonPropertyName("theor_precision")]
            public double? TheorPrecision { get; set; }

            [JsonPropertyName("exp_recall")]
            public double? ExpRecall { get; set; }

            [JsonPropertyName("cluster_size")]
            public int ClusterSize { get; set; } = 1;

            [JsonPropertyName("variant_ids")]
            public List<int> VariantIds { get; set; } = new();

            [JsonPropertyName("theoreticalPeaks")]
            public List<PeakData> TheoreticalPeaks { get; set; } = new();
        }
    }
}
