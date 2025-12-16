#pragma once

/**
 * @file GLRenderer.hpp
 * @brief OpenGL-based visualization for the IR simulation
 * 
 * Manages window creation, shader programs, and texture display.
 * Uses GLFW for window management and GLEW for OpenGL extension loading.
 * Integrates with ImGui for the control panel.
 */

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include <string>
#include <functional>

namespace irsim {

/**
 * @brief OpenGL renderer for displaying simulation results
 * 
 * This class handles:
 * - Window creation and management (GLFW)
 * - OpenGL context and extension loading (GLEW)
 * - Shader compilation and linking
 * - Texture creation and display
 * - ImGui integration
 */
class GLRenderer {
public:
    // Callback types
    using KeyCallback = std::function<void(int key, int action)>;
    using ResizeCallback = std::function<void(int width, int height)>;
    using MouseCallback = std::function<void(double x, double y, int button, int action)>;
    
    GLRenderer();
    ~GLRenderer();
    
    // Non-copyable
    GLRenderer(const GLRenderer&) = delete;
    GLRenderer& operator=(const GLRenderer&) = delete;
    
    /**
     * @brief Initialize the renderer
     * @param windowWidth Window width in pixels
     * @param windowHeight Window height in pixels
     * @param title Window title
     * @return true if initialization succeeded
     */
    bool initialize(int windowWidth, int windowHeight, const std::string& title);
    
    /**
     * @brief Shutdown the renderer and release resources
     */
    void shutdown();
    
    /**
     * @brief Check if the window should close
     * @return true if window close was requested
     */
    bool shouldClose() const;
    
    /**
     * @brief Begin a new frame
     * 
     * Polls events, clears the framebuffer, and prepares for rendering.
     */
    void beginFrame();
    
    /**
     * @brief End the frame
     * 
     * Swaps buffers and presents the frame.
     */
    void endFrame();
    
    /**
     * @brief Create a texture for displaying the simulation
     * @param width Texture width
     * @param height Texture height
     * @return OpenGL texture ID
     */
    GLuint createTexture(int width, int height);
    
    /**
     * @brief Delete a texture
     * @param textureId Texture to delete
     */
    void deleteTexture(GLuint textureId);
    
    /**
     * @brief Update texture data from CPU memory
     * @param textureId Target texture
     * @param width Texture width
     * @param height Texture height
     * @param data RGBA pixel data
     */
    void updateTexture(GLuint textureId, int width, int height, 
                       const unsigned char* data);
    
    /**
     * @brief Render a fullscreen quad with the given texture
     * @param textureId Texture to display
     */
    void renderTexture(GLuint textureId);
    
    /**
     * @brief Begin ImGui frame
     */
    void beginImGui();
    
    /**
     * @brief End ImGui frame and render
     */
    void endImGui();
    
    /**
     * @brief Set keyboard callback
     */
    void setKeyCallback(KeyCallback callback) { m_keyCallback = callback; }
    
    /**
     * @brief Set window resize callback
     */
    void setResizeCallback(ResizeCallback callback) { m_resizeCallback = callback; }
    
    /**
     * @brief Set mouse callback
     */
    void setMouseCallback(MouseCallback callback) { m_mouseCallback = callback; }
    
    // Accessors
    GLFWwindow* getWindow() const { return m_window; }
    int getWindowWidth() const { return m_windowWidth; }
    int getWindowHeight() const { return m_windowHeight; }
    bool isInitialized() const { return m_initialized; }
    
    // Get content scale for HiDPI displays
    float getContentScale() const { return m_contentScale; }

private:
    bool initGLFW(int width, int height, const std::string& title);
    bool initGLEW();
    bool initShaders();
    bool initImGui();
    void initQuad();
    
    void cleanupShaders();
    void cleanupQuad();
    void cleanupImGui();
    
    GLuint compileShader(GLenum type, const char* source);
    GLuint linkProgram(GLuint vertexShader, GLuint fragmentShader);
    
    // Static GLFW callbacks
    static void keyCallbackStatic(GLFWwindow* window, int key, int scancode, 
                                   int action, int mods);
    static void resizeCallbackStatic(GLFWwindow* window, int width, int height);
    static void mouseButtonCallbackStatic(GLFWwindow* window, int button, 
                                           int action, int mods);
    static void cursorPosCallbackStatic(GLFWwindow* window, double x, double y);
    
    // GLFW window
    GLFWwindow* m_window;
    int m_windowWidth;
    int m_windowHeight;
    float m_contentScale;
    
    // Shader program
    GLuint m_shaderProgram;
    GLint m_textureLoc;
    
    // Fullscreen quad
    GLuint m_quadVAO;
    GLuint m_quadVBO;
    
    // State
    bool m_initialized;
    
    // Callbacks
    KeyCallback m_keyCallback;
    ResizeCallback m_resizeCallback;
    MouseCallback m_mouseCallback;
    double m_lastMouseX;
    double m_lastMouseY;
};

} // namespace irsim


