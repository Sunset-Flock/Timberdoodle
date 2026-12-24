#pragma once

#include <array>
#include <optional>
#include <unordered_map>
#include <vector>

#include "../../timberdoodle.hpp"
#include "../../multithreading/thread_pool.hpp"
#include "../importer_types.hpp"
#include "../scene_write.hpp"
#include "cook.hpp"
using namespace tido::types;

// How to cook an image: the target format, and which source channel feeds each target channel.
struct ImageSlotRecipe
{
    std::string name = {};
    std::vector<u8> channel_mapping = {};
    daxa::Format target_format = {};
};

// For VDBs we extract a set of grids and then perform channel mapping by selecting from these grids.
struct VdbSlotRecipe
{
    // Appended to the source's stem to name the manifest entry.
    std::string name = {};
    std::vector<std::string> grid_names = {};
    std::vector<u8> channel_mapping = {};
    daxa::Format target_format = {};
};

using SlotRecipe = std::variant<ImageSlotRecipe, VdbSlotRecipe>;

struct ImageMaterialBinding
{
    // Local or global index.
    u32 material_index = {};
    MaterialTextureSlot slot = {};
};

struct ParsedSource
{
    struct Image
    {
        std::string name = {};
        std::vector<ImageMaterialBinding> bound_materials = {};
    };

    struct Mesh
    {
        std::optional<u32> local_material_index = {};
        std::string name = {};
    };

    struct MeshGroup
    {
        std::vector<u32> local_mesh_indices = {};
        std::string name = {};
    };

    struct Entity
    {
        glm::mat4x3 transform = {};
        EntityType type = EntityType::UNKNOWN;
        std::string name = {};
        std::optional<u32> local_mesh_group_index = {};
        // Which light list this indexes is decided by entity `type`.
        std::optional<u32> local_light_index = {};
        std::optional<u32> parent_index = {};
        std::optional<u32> first_child_index = {};
        std::optional<u32> next_sibling_index = {};
    };

    std::vector<Image> images = {};
    std::vector<Mesh> meshes = {};

    // One cook input per image/mesh slot, indexed alongside `images` and `meshes` so publish can move them onto the source row whole.
    std::vector<std::variant<ImageImporterData, VdbImporterData>> image_cook_inputs = {};
    std::vector<MeshImporterData> mesh_cook_inputs = {};

    // Images record which materials bind them, so a finished image cook can update every material that samples it.
    std::vector<MaterialWrite> materials = {};
    std::vector<MeshGroup> mesh_groups = {};
    std::vector<PointLightWrite> point_lights = {};
    std::vector<SpotLightWrite> spot_lights = {};

    std::vector<Entity> entities = {};

    u32 source_index = {};
};

// A common base for all source parse tasks.
struct SourceParseTask : Task
{
    ParsedSource parsed = {};
    bool failed = {};
};

struct ManifestRange
{
    u32 base = {};
    u32 count = {};
};

// COOKED does not mean resident: streaming belongs to SceneRuntime, which the Importer cannot see.
enum struct ImportStage
{
    REQUESTED,
    PARSE_FAILED,
    PUBLISHED,
    COOKED,
};

// One source file (a glTF, or a .vdb cooked into three images) and everything imported from it.
struct ImportedSource
{
    std::filesystem::path path = {};
    ImportStage stage = ImportStage::REQUESTED;

    // Ranges of manifest entries that this source created and thus owns.
    ManifestRange images = {};
    ManifestRange materials = {};
    ManifestRange mesh_lod_groups = {};
    ManifestRange mesh_groups = {};
    ManifestRange point_lights = {};
    ManifestRange spot_lights = {};

    // Slotmap ids in the order the parse emitted them, so a local entity index maps to the entity it became.
    std::vector<RenderEntityId> entities = {};

    // Indexed by a cook's slot_index.
    std::vector<std::variant<ImageImporterData, VdbImporterData>> image_cook_inputs = {};
    std::vector<std::vector<ImageMaterialBinding>> image_bindings = {};
    std::vector<MeshImporterData> mesh_cook_inputs = {};

    // Reaching zero moves the source to COOKED.
    u32 outstanding_cooks = {};
};

// The registry row's index rides along so the slots a backend emits can name where they came from.
struct SourceImportRequest
{
    std::filesystem::path path = {};
    u32 source_index = {};
    std::vector<SlotRecipe> recipes = {};
};

/// --- Source backends ---
/// A backend turns one source file into slots - { location, type, recipe } each - and nothing downstream learns which backend a slot came from.
/// The extension table that picks one is importer-private. Each returns its parse undispatched, so how it runs stays the Importer's decision.

// Parses the source and emits its N slots - a slice location per image/mesh, recipes from the material bindings.
auto parse_gltf_source(SourceImportRequest const & request) -> std::shared_ptr<SourceParseTask>;
// Emits one whole-file slot per recipe - the same file cooked as many ways as it is asked for.
auto parse_image_source(SourceImportRequest const & request) -> std::shared_ptr<SourceParseTask>;
// Emits one image slot per recipe, all reading the same whole .vdb.
auto parse_vdb_source(SourceImportRequest const & request) -> std::shared_ptr<SourceParseTask>;

/// --- Editor placeholders ---
/// What a material texture slot samples until its own image is cooked: ordinary imported images whose entries the Importer binds to pending slots.
/// They are cooked before the Importer constructor returns. One whose cook fails never becomes resident and reads as "no such texture".

/// --- The Importer ---
/// The Editor layer and the only writer of the Scene. It runs on the main thread, owns the source registry, and dispatches parses and cooks to the pool.
/// Nothing in Scene or SceneRuntime knows it exists.
struct Importer
{
    // Blocks until the editor's stand-in images are cooked, so a material published later always has one.
    Importer(ThreadPool * thread_pool, Scene & scene);
    ~Importer();

    // The returned index names this import in every later query. Nullopt when the path is rejected.
    auto request_import(std::filesystem::path const & path, std::vector<SlotRecipe> recipes = {}) -> std::optional<u32>;
    void tick(Scene & scene);

    auto import_stage(u32 source_index) const -> ImportStage;
    // The image manifest entries this source created. Only populated from PUBLISHED onwards.
    auto source_images(u32 source_index) const -> ManifestRange;
    // Failed parses count as idle, so pair it with any_parse_failed to tell a loaded scene from a missing one.
    auto is_idle() const -> bool;
    auto any_parse_failed() const -> bool;

    ThreadPool * thread_pool = {};

  private:
    std::vector<std::shared_ptr<SourceParseTask>> _inflight_parses = {};
    std::vector<std::shared_ptr<CookTask>> _inflight_cooks = {};

    std::vector<ImportedSource> _sources = {};
    std::unordered_map<std::filesystem::path, u32> _source_indices = {};

    // Absent where no stand-in exists, which includes every 3D image: nothing can assume what a .vdb represents.
    std::array<std::optional<u32>, s_cast<usize>(MaterialTextureSlot::COUNT)> _placeholder_manifest_indices = {};

    void publish_import(Scene & scene, ParsedSource parsed);
    // Meshes go first: they gate what can be drawn, while a pending image only costs a material its stand-in.
    void dispatch_cooks(u32 source_index);
    void resolve_cook(Scene & scene, CookTask & cook);
};
