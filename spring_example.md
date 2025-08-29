# Spring Boot: call Python OCR service and store JSON to DB

This file explains how to call the Flask OCR service from Spring Boot and persist results with Spring Data JPA.

1) RestTemplate (synchronous) example

- Controller snippet that receives an uploaded file from client, forwards to Python service, and saves results.

```java
// ByteArrayResource that exposes filename
public class NamedByteArrayResource extends ByteArrayResource {
    private final String filename;
    public NamedByteArrayResource(byte[] byteArray, String filename) {
        super(byteArray);
        this.filename = filename;
    }
    @Override
    public String getFilename() {
        return this.filename;
    }
}

// Usage in a service
@Autowired
private RestTemplate restTemplate;

public List<TimetableEntry> forwardToPythonAndSave(MultipartFile file) throws IOException {
    String url = "http://python-host:5001/parse-timetable";
    MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
    body.add("file", new NamedByteArrayResource(file.getBytes(), file.getOriginalFilename()));

    HttpHeaders headers = new HttpHeaders();
    headers.setContentType(MediaType.MULTIPART_FORM_DATA);

    HttpEntity<MultiValueMap<String, Object>> requestEntity = new HttpEntity<>(body, headers);

    ResponseEntity<Map> response = restTemplate.postForEntity(url, requestEntity, Map.class);
    Map respBody = response.getBody();
    List<Map<String,Object>> slots = (List<Map<String,Object>>) respBody.get("slots");

    // convert slots -> TimetableEntry entities and save via repository
    List<TimetableEntry> entities = slots.stream().map(m -> {
        TimetableEntry e = new TimetableEntry();
        e.setDay((String)m.get("day"));
        e.setStartTime((String)m.get("start_time"));
        e.setEndTime((String)m.get("end_time"));
        e.setGridIndex(((Number)m.get("grid_index")).intValue());
        e.setNumSlots(((Number)m.get("num_slots")).intValue());
        return e;
    }).collect(Collectors.toList());
    repository.saveAll(entities);
    return entities;
}
```

2) WebClient (reactive) example

```java
@Autowired
private WebClient webClient;

public Mono<List<TimetableEntry>> forwardToPythonAndSaveReactive(FilePart file) {
    return file.content().map(dataBuffer -> {
        byte[] bytes = new byte[dataBuffer.readableByteCount()];
        dataBuffer.read(bytes);
        DataBufferUtils.release(dataBuffer);
        return bytes;
    }).collectList().flatMap(list -> {
        // join parts into single byte[] (for small files it's fine)
    }).flatMap(bytes -> {
        MultipartBodyBuilder builder = new MultipartBodyBuilder();
        builder.part("file", bytes).filename("upload.jpg");
        return webClient.post().uri("http://python-host:5001/parse-timetable")
            .contentType(MediaType.MULTIPART_FORM_DATA)
            .body(BodyInserters.fromMultipartData(builder.build()))
            .retrieve().bodyToMono(new ParameterizedTypeReference<Map<String,Object>>() {})
            .map(m -> (List<Map<String,Object>>)m.get("slots"))
            .map(this::convertAndSave);
    });
}
```

3) JPA Entity example (simplified)

```java
@Entity
public class TimetableEntry {
    @Id @GeneratedValue
    private Long id;
    private String day;
    private String startTime;
    private String endTime;
    private Integer gridIndex;
    private Integer numSlots;
    private OffsetDateTime createdAt = OffsetDateTime.now();
    // getters/setters
}
```

Notes:
- Prefer letting Spring Boot handle DB access.
- For large throughput, consider async queuing (e.g., push result into Kafka or DB insert job) to avoid blocking request threads while DB writes.
