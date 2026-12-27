using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Azure.Functions.Worker;
using Api.Parsers;
using Api.Models;
using System.Text.Json;
using System.Net.Http.Json;

namespace Api.Functions;

public class UploadFile
{
    private readonly CsvParser _parser;
    private readonly HttpClient _httpClient;
    private readonly string _pythonBaseUrl;

    public UploadFile(CsvParser parser)
    {
        _parser = parser;
        _httpClient = new HttpClient { Timeout = TimeSpan.FromMinutes(2) };
        _pythonBaseUrl = (Environment.GetEnvironmentVariable("PYTHON_ENGINE_URL") ?? "http://localhost:8000").TrimEnd('/');
    }

    [Function("UploadFile")]
    public async Task<IActionResult> Run(
        [HttpTrigger(AuthorizationLevel.Anonymous, "post", Route = "upload")] HttpRequest req)
    {
        var form = await req.ReadFormAsync();
        var file = form.Files.GetFile("file");

        if (file == null)
            return new BadRequestObjectResult("No se subió ningún archivo.");

        var anode = form.ContainsKey("anode") ? form["anode"].ToString() : "Cu";
        var isStripped = form.ContainsKey("isStripped") && form["isStripped"] == "true";

        using var stream = file.OpenReadStream();
        var data = _parser.Parse(stream);
        data.Anode = anode;

        var pyRequest = new
        {
            two_theta = data.TwoTheta,
            intensity = data.Intensity,
            anode = anode,
            is_stripped = isStripped
        };

        try
        {
            var response = await _httpClient.PostAsJsonAsync($"{_pythonBaseUrl}/api/math/process", pyRequest);

            if (!response.IsSuccessStatusCode)
            {
                var errorBody = await response.Content.ReadAsStringAsync();
                return new ObjectResult(new { error = $"El motor Python devolvió {(int)response.StatusCode}: {errorBody}" })
                {
                    StatusCode = StatusCodes.Status502BadGateway
                };
            }

            var pyResult = await response.Content.ReadFromJsonAsync<JsonElement>();

            var cleanedArray = pyResult.GetProperty("cleaned_intensity").EnumerateArray().Select(x => x.GetDouble()).ToArray();
            data.Intensity = cleanedArray;

            if (pyResult.TryGetProperty("top_peaks", out JsonElement peaksElement))
            {
                data.TopPeaks = JsonSerializer.Deserialize<List<PeakData>>(
                    peaksElement.GetRawText(),
                    new JsonSerializerOptions { PropertyNameCaseInsensitive = true }) ?? new List<PeakData>();
            }
        }
        catch (HttpRequestException ex)
        {
            return new ObjectResult(new { error = $"No se pudo conectar al motor Python: {ex.Message}" })
            {
                StatusCode = StatusCodes.Status503ServiceUnavailable
            };
        }
        catch (TaskCanceledException)
        {
            return new ObjectResult(new { error = "Tiempo de espera agotado al conectar con el motor Python." })
            {
                StatusCode = StatusCodes.Status504GatewayTimeout
            };
        }

        return new OkObjectResult(data);
    }
}
